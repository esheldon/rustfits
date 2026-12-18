Known limitations
=================

rustfits aims for parity with astropy and fitsio on the modern
FITS feature set, but a handful of edge cases aren't yet
implemented (or are deliberately out of scope).  This page lists
them and shows the workaround where one exists.

Each item is tagged:

* **(not yet)** — on the roadmap; will land when prioritized or
  when a user prompts for it.  File an issue if you hit one.
* **(by design)** — deliberately not supported; the workaround
  is the recommended path.

Tables
------

* **TNULL masking on VLA columns** *(not yet)* — ``mask_null=True``
  works for fixed B/I/J/K columns but raises on VLA columns with
  a TNULL card in the header.  Read with ``mask_null=False`` and
  apply the mask yourself for now.
* **Variable-length columns with TDIMn** *(not yet)* — TDIMn on
  a P/Q column would reshape each heap cell to the declared
  dims, useful for VLA-of-images, but with a quirk: the spec only allows ONE
  variable axis per cell, so fully variable ``(n, m)`` shapes aren't
  expressible in FITS without padding.
* **``TDISPn`` on write** *(by design)* — the display-format hint
  isn't emitted by rustfits's writers.  Add it by hand via
  ``header["TDISP1"] = ...`` if you need it; it's informational
  per the spec.

Images
------

The image surface (read, slice, write, ``extend``, ``__setitem__``,
BLANK / MaskedArray, BSCALE/BZERO, unsigned-int trick) is
feature-complete for both uncompressed and tile-compressed HDUs.
One narrow gap:

* **Per-tile ZBLANK column** *(not yet)* — a blank value in the header
  of compressed integer images is supported.  The convention also
  allows a per-tile *column*-form ZBLANK; rustfits doesn't read
  it.  Rare in practice — cfitsio typically emits the header
  form even for DITHER_2.

General
-------

* **Multithreaded throughput (GIL release)** *(not yet)* — rustfits
  releases the GIL only during remote (``http`` / ``ftp``) whole-file
  downloads and the ranged-mode open probe.  The heavy CPU paths —
  tile decode/encode, large chunked I/O, checksum — currently hold
  it, so several Python threads calling into rustfits serialize on
  those.  Ranged-mode block fetches also hold it, and that one is
  deliberate, not a gap: releasing the GIL mid-read while the
  per-file lock is held would invert the lock/GIL ordering and risk
  deadlocking multithreaded callers, so other threads instead wait
  out the network round trip.  Single-threaded use is unaffected
  (the common case).  Releasing the GIL around the pure-Rust
  decode/encode spans is a targeted future change, gated on a real
  multithreaded workload — file an issue if you have one.
* **Random groups** (``GROUPS=T``, ``PTYPEn``) *(by design)* — legacy format;
  vanishingly rare in new files.  Not on the roadmap.

Files and compression
---------------------

* **Whole-file gzip holds the file in RAM** *(by design)* — a
  ``.gz`` path is decompressed into memory on open, and for a
  writable mode (``r+`` / ``w+``) the in-memory buffer is
  recompressed and written back (atomically) to the ``.gz`` path on
  :meth:`~rustfits.FITS.close` or :meth:`~rustfits.FITS.sync`.
  Because gzip isn't randomly seekable and FITS needs random access,
  the *entire* file lives in RAM while open (the same caveat as
  ``mem://``).  The new bytes reach disk at close/sync (a finalizer
  flushes a forgotten-to-close file as a safety net, but the context
  manager is the reliable path).

  More to the point, **prefer per-HDU compression over whole-file
  compression**.  Tile-compressed images (the ``compress=...``
  argument to ``create_image_hdu`` / ``write_image``) and
  compressed tables (``compress=...`` on ``create_table_hdu`` /
  ``write_table``) generally beat a whole-file ``.gz`` on every
  axis that matters:

  - **Storage** — the tile-compression conventions apply the codec
    suited to the data (RICE / HCOMPRESS / GZIP with byte-shuffle,
    optional float quantization), so they typically compress
    tighter than gzipping the raw byte stream.
  - **Memory** — a ``.gz`` must be decompressed *in full* into RAM
    before any byte is readable (gzip isn't seekable; FITS needs
    random access).  Tile compression decodes only the tiles you
    touch, keeping peak memory near the size of your slice rather
    than the whole image or table.
  - **Speed** — partial and scattered reads pull only the needed
    tiles (and the per-tile cache makes repeated access cheap),
    whereas whole-file gzip pays the full-decompress cost up front
    on every open.

  To write a compressed file, write a plain ``.fits`` and choose
  tile/HDU compression per HDU — see the compression sections of
  the image and table guides.

* **Bytes after the last HDU are not preserved** *(by design)* —
  the FITS standard allows other blocks after the last HDU (zero
  padding from tape blocking is the usual case).  rustfits ignores
  them when reading.  Adding an HDU removes them, so that the new
  HDU directly follows the last one, and other changes to the file
  may keep or overwrite them.

* **Ranged remote reads are read-only and need server ``Range``
  support** *(by design)* — ``remote="ranged"`` requires the HTTP
  server to honor ``Range`` requests; a server that ignores them
  raises at open rather than silently downloading the whole file
  you specifically asked not to download (the error suggests
  ``ranged=False``).  Ranged files are read-only, ``.gz`` URLs are
  rejected (gzip isn't seekable), and
  :meth:`~rustfits.FITS.to_bytes` raises.  Reading *most* of a
  file through ranged mode is slower than the default
  download-then-open — the bytes arrive as serialized block
  fetches, each paying a network round trip — so match the mode to
  the access pattern: small fraction → ``"ranged"``, whole file →
  default download.  See :ref:`ranged-reads`.

Cross-tool interop caveats
--------------------------

These aren't rustfits limitations per se — they're points where
the FITS ecosystem disagrees and rustfits picks one side.

* **Compressed tables in astropy and fitsio** — neither library
  implements the tiled-table compression convention.  astropy
  7.2.0 and fitsio 1.3.0 both open a compressed table *without
  raising*, but don't decompress it: the HDU appears as a one-row
  binary table whose ``1QB`` cells hold the raw compressed bytes,
  not the table's rows.  This is true of any compressed table,
  including ones written by cfitsio's ``fpack``.  To use such a
  table with those libraries, read it with rustfits and pass the
  array along (e.g. ``astropy.table.Table(hdu.read())``), or
  uncompress the file with cfitsio's ``funpack`` first.  astropy
  support is tracked in `astropy issue #19983
  <https://github.com/astropy/astropy/issues/19983>`_.
* **astropy ``1PX(N)`` parser** — astropy 7.2.0 rejects bit-
  packed VLA columns (``1PX``/``1QX``) with ``VerifyError``
  during column setup.  rustfits writes spec-conforming
  ``1PX(maxbits)`` headers, but astropy can't currently read
  them; fitsio (built on cfitsio) reads them fine.  See the
  pinning test ``test_astropy_pxqx_documented_limitation``.
* **astropy ``CompImageHDU`` verify_checksum** — astropy's
  ``verify_checksum`` for compressed HDUs has its own internal
  bug (TypeError on ``_compute_checksum(None)``) that triggers
  on its own writes too.  rustfits's self-verify is correct;
  we don't cross-verify ZHECKSUM against astropy.
* **Float RICE images from rustfits 0.1.0 to 0.1.8** — these have
  a wrong header value that astropy can't handle.  See
  :ref:`repair-float-rice` below.
* **i8 (``TLONGLONG``) RICE compression** — cfitsio's encoder
  doesn't support 64-bit RICE; fitsio refuses the write.
  rustfits rejects ``compress=Rice1()`` + i8 dtype upfront and
  points at ``compress=Gzip2(...)`` instead.  A RICE stream
  with 8-byte pixels (``BYTEPIX=8``) has no reference
  implementation anywhere, so rustfits refuses to read one too.
  A 64-bit image holding a 4-byte RICE stream (``ZBITPIX=64``
  with ``BYTEPIX=4``, which astropy 7 writes for int64 input) is a
  different layout and reads normally.

.. _repair-float-rice:

Repairing float RICE images from older versions
-----------------------------------------------

rustfits 0.1.0 to 0.1.8 wrote a wrong ``BYTEPIX`` value (-4 or -8
instead of 4) in the header of float images compressed with
``Rice1``.  astropy 7 crashes on these files and astropy 8 refuses
to read them.  rustfits and fitsio read them correctly, and the
pixel data is fine, so only the header needs fixing.

To repair a file in place, using astropy:

.. code-block:: python

   from astropy.io import fits

   with fits.open(
       fname, mode="update", disable_image_compression=True
   ) as hdus:
       for hdu in hdus:
           hdr = hdu.header
           if hdr.get("ZCMPTYPE") == "RICE_1" and hdr.get("ZVAL2", 4) < 0:
               hdr["ZVAL2"] = 4

Keep ``disable_image_compression=True``: it makes astropy edit the
header without decompressing the image.  Files that don't have the
problem are left unchanged, so it is safe to run on a whole
directory.  Checksums stay valid.

Integer images, and float images compressed with other algorithms,
were not affected.

# Dev reference — cfitsio sources for byte-exact ports, large perf fixtures

*Extracted from `CLAUDE.md` to keep the always-loaded file lean.
Read this when debugging or extending a cfitsio port in `src/zimage/`, or setting up a large benchmark fixture.  `CLAUDE.md` carries the short summary + a pointer here.
Section cross-references ("above" / "below" / "see the X section")
may point at a sibling file in `docs/internal/` — the doc map in
`CLAUDE.md` says where each section lives.*

## Reference sources for byte-exact ports

Several decoders/encoders in `src/zimage/` are direct ports of
cfitsio C source (HCOMPRESS, PLIO, RICE, GZIP framing details,
the Park-Miller dither sequence).  When debugging or extending
these, side-by-side comparison with cfitsio is the fastest path
to correctness.

The reference C source lives in the fitsio repo's bundled
tarball:

1. Clone fitsio (any recent release works; it pins the cfitsio
   version it ships against):
   `git clone https://github.com/esheldon/fitsio  ~/git/fitsio`
2. Untar the bundled `cfitsio-<X>.<Y>.<Z>.tar.gz` next to it:
   `cd ~/git/fitsio && tar xzf cfitsio-*.tar.gz`
3. Reference paths in the rest of this document are written as
   `<cfitsio>/fits_hdecompress.c`, etc.  `<cfitsio>` resolves to
   the untarred directory (e.g. `~/git/fitsio/cfitsio-4.6.4`).

Notable files for ZIMAGE work:

- `<cfitsio>/fits_hcompress.c` / `fits_hdecompress.c` — HCOMPRESS_1
  encode/decode + hsmooth.
- `<cfitsio>/pliocomp.c` — PLIO_1 encode + decode (`pl_p2li` /
  `pl_l2pi`).
- `<cfitsio>/ricecomp.c` — RICE_1 encode/decode.
- `<cfitsio>/imcompress.c` — top-level tile compression dispatch +
  GZIP / fallback-column wiring.
- `<cfitsio>/quantize.c` — float quantization, Park-Miller table,
  dither method selection.
- `<cfitsio>/fitsio2.h` — internal types and constants
  (e.g. `BYTE_IMG = 8`, `SHORT_IMG = 16`, `LONG_IMG = 32`).

Function names in `src/zimage/hcompress.rs` mirror cfitsio's
`fits_hdecompress.c` exactly, so `diff <cfitsio>/fits_hdecompress.c
src/zimage/hcompress.rs` is a useful debugging tool.  The RICE
encoder in `src/zimage/rice.rs::encode_rice` is a structural port
of cfitsio's `fits_rcomp` / `_short` / `_byte` family — the
per-bytepix arithmetic (pdiff truncation, ZigZag, dpsum/psum cast)
matches byte-for-byte, but the encoder is a single function
(`encode_rice`) rather than three separate functions and uses a
clean `BitWriter` rather than cfitsio's `Buffer` struct.  Byte-
exactness is verified by the heap-comparison tests in
`tests/test_image_compressed_write_rice.py`.

## Performance / large fixture files

The Performance TODO section below mentions a 12 GB GZIP_2
benchmark file.  That fixture is per-user (lives on the repo
owner's disk; not committed, not downloadable from CI).  When
profiling on a fresh machine, generate an equivalent: any large
real-world float-image survey file (DECam, HSC, etc.) compressed
with fitsio + `compress='GZIP_2', tile_dims=(<rows>, <cols>)` works.
Alternatively, synthesize:

```python
import numpy as np, fitsio
data = np.random.default_rng(0).standard_normal((30000, 50000),
                                                dtype=np.float64)
fitsio.write('big.fits.fz', data,
             compress='GZIP_2', tile_dims=(100, 100))
```

The point of the benchmark is throughput on long chunked reads;
the file's *content* doesn't matter, just its size and tile count.

# Performance TODO (full bench findings) + header-derived metadata caching

*Extracted from `CLAUDE.md` to keep the always-loaded file lean.
Read this when picking up an open perf item, revisiting lazy open, or touching the per-HDU `meta()` caches / `CardsWriteGuard`.  `CLAUDE.md` carries the short summary + a pointer here.
Section cross-references ("above" / "below" / "see the X section")
may point at a sibling file in `docs/internal/` — the doc map in
`CLAUDE.md` says where each section lives.*

## Performance TODO

Open perf investigations not yet measured.  Add to this list (with
a one-line "why we suspect" and a "how to check") when something
worth checking comes up; cross items off as they ship.

1. ✅ **Opening a file with many HDUs.**  Done 2026-05-30.
   `perf/perf-fits-open-many-hdus.py` sweeps N ∈ {100, 1000, 10000},
   builds a fixture with N minimal image HDUs (1-byte u1), and
   times fresh open per iter in two regimes.

   **Result: both rustfits and fitsio scale linearly** (per-HDU
   time flat across the 100× range in N — rustfits 3.6–4.1 µs/HDU,
   fitsio 5.7–6.1 µs/HDU on the apples-to-apples walk).  No
   quadratic-on-open bug.  On the apples-to-apples comparison
   (rustfits eager parse vs fitsio open + `update_hdu_list()`),
   **rustfits is ~1.6× FASTER** at every N.

   Two regimes per N because the constructors have different
   contracts: rustfits is EAGER (`parse_hdus_from_file` runs at
   open), fitsio is LAZY at construction (no HDU list built until
   first access — at which point fitsio also walks every HDU, not
   just the requested one).  The "bare open" row therefore shows
   rustfits "slower" — it's honestly doing real work fitsio is
   deferring; the "open + walk all HDUs" row is the truthful
   comparison and the one that would show a quadratic bug if
   there was one.

2. **Discuss: should rustfits be lazy on open like fitsio?**  The
   bench above (item 1) showed rustfits's eager `parse_hdus_from_file`
   is fast on a local SSD — ~4 µs/HDU, so even a 10 k-HDU file opens
   in ~40 ms.  But the cost scales linearly with N, and on slow /
   high-latency filesystems (GPFS / Lustre / network-mounted
   archives) where every seek is a network round trip, that
   ~4 µs/HDU could explode to milliseconds/HDU — a 10 k-HDU file
   would take seconds to open even before the user has touched any
   HDU.

   The benefit of fitsio's model is NOT "skip the HDUs you don't
   read" — once you touch ANY HDU it walks them all (`fits[0]`,
   `__repr__`, `len(fits)` after touch all trigger
   `update_hdu_list()`).  The benefit is purely REPL ergonomics:
   `f = fitsio.FITS(fname)` returns immediately so the prompt comes
   back fast, even on a slow filesystem.  Total parse cost is the
   same — just shifted from the constructor to the first access.

   Reasons to stay eager (what the codebase assumes today):
   simpler invariants (`fits[i]` is O(1), never raises a parse
   error after construction); `len(fits)` works immediately;
   the shared `Arc<FileLayout>` model in `common.rs` relies on
   knowing every HDU's offset up front so cross-HDU growth (header
   grow, image extend, table append) can atomically bump later
   offsets — every mutation site would need a "walk before shift"
   guard, which is a wide cross-cutting surface easy to miss.

   **Scope cut: lazy is read-only only.**  Reject `lazy=True` with
   `mode != "r"` in the constructor and the entire mutation guard
   surface disappears (mutation pymethods are unreachable when
   lazy=True).  This collapses the change from "audit every
   shift_file_tail_and_update_offsets caller" to "wire one new
   cursor into the read-side getters."  Read-only is also the
   workload where slow-filesystem latency actually matters — write
   workflows tend to be local-scratch.

   **Three options — NOT mutually exclusive.**  These can ship
   independently and a future state could combine multiple
   (e.g. C provides fitsio-feel for the REPL while A provides the
   top-level batch-script form; both address different use cases
   and don't conflict).

   **Option A — top-level `rustfits.read(fname, ext=N, lazy=True)`.**
   Smallest viable form for the batch case.  Bypasses the `FITS`
   pyclass entirely: open the file, walk HDUs 0..N-1 parsing just
   enough header to compute each one's data extent + advance the
   cursor, then call the existing per-HDU read code on the matched
   offset.  Returns the array (and optionally header, like the
   existing `rustfits.read`).  No warm handle, no `FITS` object
   lifecycle, no offset cache — two calls = two walks.  Pros: tiny
   code change (~150 lines), zero invariant changes, ships
   immediate value for batch scripts on archive filesystems (the
   dominant slow-FS case).  Cons: doesn't help the REPL / multi-HDU
   workflow.

   **Option B — `FITS(fname, "r", lazy=True)` per-HDU cursor.**
   Warm-handle form with genuine pay-per-HDU.  Constructor parses
   only HDU 0; subsequent `fits[i]` triggers
   `ensure_parsed_through(i)` which walks the cursor forward,
   pushing new `HduOffsets` as it goes.  `len(fits)` and
   `__iter__` trigger a full walk (forced eager).  `__repr__`
   shows only the parsed HDUs plus a "(lazy; N additional HDUs
   not yet inspected)" banner.  Pros: matches fitsio's REPL
   ergonomics PLUS genuine pay-per-HDU for partial-walk patterns
   (`fits[0]`, `fits[1]` = 2 HDUs parsed, not all N).  Cons:
   `FileLayout` grows a parse cursor + `complete: AtomicBool`;
   ~100-200 lines including repr tweak; lazy mode adds one new
   user-visible kwarg with its own test surface.

   **Option C — `FITS(fname, "r", lazy=True)` defer-the-full-walk
   (fitsio's model).**  Smallest of the three, ~50-100 lines.
   Constructor skips `parse_hdus_from_file` entirely; the FIRST
   access to anything that needs offsets (`fits[i]`, `__len__`,
   `__iter__`, `__repr__`) triggers the walk all at once,
   identical to today's eager parse just deferred.  After first
   touch the FileLayout is identical to today's at-construction
   state — every subsequent access is O(1).  Mechanics:
   `FileLayout` gets a `walked: AtomicBool`; a small
   `ensure_walked()` helper runs the walk under a mutex + Acquire
   load, idempotent on subsequent calls.  A handful of `FITS`
   pymethods that touch offsets prepend `self.ensure_walked()?;`.
   HDU pymethods don't change (once you have an HDU object via
   `fits[i]`, the walk already happened).  Pros: smallest LOC of
   the three; no shared refactor needed; total parse cost
   unchanged (just deferred) so steady-state behavior is
   identical.  Cons: only buys REPL feel — first access still
   walks every HDU; strictly weaker than B for partial-walk
   patterns.

   **Default vs opt-in for B and C.**  fitsio's lazy IS the
   default — there's no opt-in kwarg.  Two routes for rustfits:
   - **`lazy=True` opt-in kwarg (default eager).**  Backwards
     compatible: existing user code keeps today's "construct =
     parse" semantics including the error timing (corrupt-HDU
     errors surface at the `FITS(fname)` call).  Explicit signal
     that the user is opting into the deferred model.  This is
     the safer default for a library that already shipped with
     eager semantics.
   - **Lazy by default (matching fitsio).**  Migration-friendly;
     no kwarg discovery burden.  But shifts error timing —
     corrupt HDU 17 fails at `fits[i]` or `len()` instead of
     `FITS(fname)`.  Existing test code that does `try:
     FITS(fname) except IOError:` would need to move the except
     to the first access.

   Recommendation: start with `lazy=True` opt-in to avoid
   silently changing error semantics for existing users.  Flip
   the default later if real-world usage shows the opt-in form
   is awkward.

   **Shared enabling refactor (only needed for A + B; C doesn't
   need it; ~50 lines).**  Pull the per-HDU walk step (parse
   header at offset, compute data extent, advance cursor) out of
   `parse_hdus_from_file` into a stand-alone iterator/primitive.
   Then today's `parse_hdus_from_file` consumes it to completion,
   Option A drives it until match, Option B holds it and consumes
   on demand.  No code duplication between A and B.  Option C
   reuses `parse_hdus_from_file` verbatim under the
   `ensure_walked()` guard — no refactor needed.

   **Composition.**  The realistic shipping shape is probably
   **C + A**: C gives fitsio-feel for interactive / REPL use of
   the `FITS` handle (cheapest to build, matches the model
   migrating users already understand); A gives the genuine
   one-shot read-this-HDU shortcut that bypasses the handle
   entirely.  B is the most powerful but also the most code;
   defer until C + A are in the wild and there's evidence the
   warm-handle-with-partial-walk pattern matters.

   **How to validate.**  Bench `perf-fits-open-many-hdus.py` on
   a GPFS mount (the user's HPC has access) to quantify the
   per-seek penalty.  If a 1000-HDU file's eager open is e.g.
   1 s on GPFS vs 4 ms on SSD, the case for shipping at least
   C (and maybe A) is concrete.  The companion
   `perf-fits-open-one.py` script times a single open against a
   pre-existing path (build a fixture today with `PERF_KEEP=1`,
   come back days later when the FS metadata cache has actually
   evicted, time the cold open) — see its docstring for the
   archive-cold workflow.

   **Bench findings (2026-05-30) — shelved pending user
   complaint.**  Ran `perf-fits-open-many-hdus.py` on local SSD,
   a local HDD `/tmp`, and a GPFS mount; also ran with `--cold`
   (no warmup, worst-sample) and against `vmtouch -e`-evicted
   fixtures on GPFS.

   - **rustfits scales linearly on every filesystem tested**
     (per-HDU time flat across 100×–10000× range in N): 3.6–4.1
     µs/HDU on SSD, 10–11 µs/HDU on HDD /tmp, 11–14 µs/HDU on
     GPFS.  No quadratic-on-open bug.
   - **rustfits is 1.2×–1.6× FASTER than fitsio** on the
     apples-to-apples walk across every regime.
   - **Eager-open absolute cost on GPFS** (warm + OS-evicted
     are equivalent here): 1.3 ms at N=100, 11 ms at N=1000,
     111–148 ms at N=10000.  Tolerable for any interactive use.
   - **OS page cache eviction (`vmtouch -e`) had no effect** —
     the GPFS pagepool is the dominant cache layer and isn't
     reachable from userspace.  We could not measure a
     *truly* archive-cold open (file untouched for days +
     pagepool evicted under memory pressure); that's the regime
     that would make lazy a clear win, but we lack a test path
     to it without waiting days or finding a real archive
     fixture.
   - **Verdict**: no smoking gun.  Within everything we can
     measure, eager open is fast on GPFS.  Shelved pending
     either (a) a real user complaint about slow open on a
     cold-archive file, or (b) future opportunity to time a
     genuinely cold archive fixture (multi-week-old multi-HDU
     survey file) — the unmeasured regime that could still
     surprise us.  When either of those lands, the design space
     above (A / B / C, plus the shared iterator refactor) is
     ready to pick from.

3. ✅ **Table append (uncompressed + compressed).**  Done.
   `perf/perf-table-append.py` covers all four variants
   {uncompressed, ZTABLE} × {fixed-only, with VLA}, building
   N rows by N/K calls to `append(K rows)` vs one `write_table`
   of all N.  Each build runs in a subprocess for a clean
   `ru_maxrss`; fitsio write-once appears as a reference on the
   uncompressed variants only (no fitsio ZTABLE writer).

   **Findings (N=100 k, chunks 1000/10000; default ZTILELEN
   ≈ 16 k rows):**
   - Uncompressed fixed-only: 1.03×–1.27× slower than write-once
     (essentially flat at chunk=10 k).  Linear scaling, RSS
     identical to write-once.
   - Uncompressed VLA: 0.93×–1.19× — chunk=10 k is actually
     *faster* than write-once, AND peak RSS drops from 216 MB
     (write-once) to ~166 MB (append, either chunk size) =
     **1.3× less peak RSS**.  The write-once path plans the
     whole heap layout in RAM up front; the append loop pays it
     incrementally.  The real bounded-memory win on the table
     side.
   - ZTABLE fixed-only: **14.3×–15.4× SLOWER** — the
     merge-into-partial-last-tile re-encode dominates when
     chunks << ZTILELEN.  Both chunk sizes (1 k and 10 k) are
     below ZTILELEN so every append touches the trailing tile.
     RSS comparable to write-once.  Surfaced as a follow-up
     item (#10 below).
   - ZTABLE VLA: 6.3×–6.7× slower — same merge-tile cost in
     absolute terms, but the write-once baseline is 3× the
     fixed-only case so the relative ratio is softer.

   Documented in `docs/tutorial/performance.rst` under
   "Incremental table builds".

4. ✅ **2-D image extend (uncompressed + compressed).**  Done.
   `perf/perf-image-extend-2d.py` and
   `perf/perf-compressed-image-extend-2d.py` cover the mosaic /
   strip-build pattern on a (20,000 × 4,000) f4 image.

   **Findings (uncompressed):** rustfits extend matches rustfits
   write-once on time (~117 ms either way) and achieves a ~5×
   peak-RSS win at chunk=100 rows (70 MB chunk vs 363 MB
   whole-array).  fitsio CAN extend uncompressed images via
   `f[0].write(strip, start=(row, 0))`, and fitsio extend gets
   the same bounded-memory benefit; rustfits extend is ~2×
   faster than fitsio extend (same ratio as write-once, so it's
   general per-call overhead in fitsio).  fitsio also holds
   ~80 MB more RAM during write-once (440 vs 363 MB) — likely
   an extra byteswapped copy rustfits avoids.

   **Findings (compressed, GZIP_2, tile=(100, cols)):**
   - multi-tile chunks (10 tiles per call): 1.5× write-once, 1.8× less RAM
   - exact-tile chunks (1 tile per call): 7.6× write-once
   - sub-tile chunks (½ tile per call): **21.6× write-once** —
     same partial-last-tile re-encode pattern as the ZTABLE
     small-chunk append finding.  For mosaic builds align chunks
     to a multiple of tile-rows to avoid the re-encode tax.
     **Fixed in TODO #12** via `hdu.extending()` context manager:
     mid-context tile-aligned drains (triggered by a 32 MB RAM
     cap) plus one final residual drain at `__exit__` collapses
     N partial-tile re-encodes into 1.  Sub-tile chunks drop
     from 22.3× → 1.26× write-once; exact-tile from 7.7× →
     1.26×; multi-tile from 1.54× → 1.15×.  Peak RSS at sub-
     tile chunks is 364 MB (1.7× LESS than write-once's 626 MB)
     because the cap bounds the buffer.  See TODO #12 below
     for the full numbers + design.

   **Bench methodology note:** `_data.des_array` was rewritten to
   generate in row-strips because the naive
   `rng.standard_normal((R, C))` + `rng.random((R, C)) < zero_frac`
   pattern allocates two full-image temporaries before freeing
   them, inflating peak RSS by ~2× for the write-once row and
   making the bounded-memory win look better than it is.  After
   the fix, peak RSS reflects "the user's array + FITS handle
   overhead", not "the user's array + numpy data-gen churn".

   fitsio cannot extend compressed images
   (`fits status = 107: tried to move past end of file`), so the
   compressed bench is rustfits-only on the extend rows.

   Documented in `docs/tutorial/performance.rst` under
   "2-D image extend".

5. ✅ **`repack()` timing on a large heap.**  Done 2026-05-30.
   Three benches landed: `perf/perf-table-repack.py`,
   `perf/perf-compressed-image-repack.py`,
   `perf/perf-table-compressed-repack.py`.  All sweep 10 / 100 /
   1000 MB heap; each fixture is built in the parent process and
   repack runs in a fresh subprocess so the reported peak RSS is
   repack alone.

   **Findings as of 2026-05-30 — only ZTABLE was bounded-
   memory at the time of this bench** (state since changed —
   see TODO #11 closure for the streaming rewrite that
   brought BINTABLE-VLA and ZIMAGE to the same ~50 MB-flat
   profile):

   - **BINTABLE VLA repack** (then): RSS scaled 1:1 with PCOUNT.
     1 GB heap → 1049 MB peak RSS, 451 ms.  Whole-heap-into-RAM.
   - **ZIMAGE compressed-image repack** (then): RSS scaled at
     ~1.5× PCOUNT (live and orphan halves of the heap coexist
     in RAM during the copy walk).  1 GB heap → 1787 MB peak,
     819 ms.  Whole-heap-into-RAM.
   - **ZTABLE compressed-table repack** (then and now): **RSS
     flat at ~50 MB** regardless of heap size.  10 MB / 100 MB
     / 1 GB heaps all report 50 MB peak (= baseline).  Time
     scales linearly at ~6 GB/s effective heap throughput.
     The streaming + staging impl really does work (chunked
     in-file copy + a small move-plan vector; no heap-in-RAM
     allocation).

   **What changed since** (2026-05-31, TODO #11): the
   BINTABLE-VLA and ZIMAGE paths were rewritten to use the
   same streaming + staging pattern, sharing
   `stream_copy_in_file` and `grow_file_to_at_least` lifted
   into `src/common.rs`.  1 GB heap on both now: ~50 MB peak,
   94 ms (BINTABLE VLA) / 190 ms (ZIMAGE).

   **Tooling fix discovered**: the existing extend benches were
   using `resource.getrusage(RUSAGE_SELF).ru_maxrss` to measure
   subprocess RSS.  On Linux that value is accumulated in
   `signal_struct` and inherited across `fork+exec`, so a
   subprocess spawned by a heavy parent reports the parent's
   peak rather than its own.  Fixed by adding a shared
   `h.vm_hwm_kb()` helper in `_harness.py` that reads
   `/proc/self/status:VmHWM` (the kernel's per-task high-water,
   reset on exec) and routing all six RSS-measuring perf scripts
   through it.

   **Practical guidance** (as of 2026-05-31): all three repack
   flavors (ZTABLE, ZIMAGE, BINTABLE-VLA) are now safe at any
   heap size — bounded ~50 MB peak RSS via the shared
   streaming + staging implementation.  See TODO #11 below for
   the rewrite details.

   Documented in `docs/tutorial/performance.rst` under
   "``repack()`` — peak RSS scaling at large heap".

6. ✅ **Compressed-image `__setitem__` cost.**  Done 2026-05-30.
   `perf/perf-compressed-image-setitem.py` sweeps 4 selections
   {single pixel, 1-tile-aligned, 4-tile-spanning, 16-tile-
   aligned} × 8 algorithms {uncompressed, GZIP_1, GZIP_2,
   RICE_1, HCOMPRESS_1, PLIO_1, GZIP_1 unquantized-f4, GZIP_1
   quantized-f4} on a (256, 256) image with (32, 32) tiles.

   **Findings**:
   - **Per-call cost is dominated by per-tile re-encode**, as
     expected.  Single-pixel writes cost 19–197 µs depending on
     algorithm vs ~3 µs for uncompressed (the memcpy floor).
   - **PLIO_1 is fastest** at ~19 µs single-pixel
     (run-length encoding makes decode + re-encode trivial);
     **quantized f4 is slowest** at ~197 µs (re-quantization
     against the existing per-tile bscale/bzero/seed dominates).
     RICE_1 and HCOMPRESS_1 are 40–146 µs; the GZIP variants
     are 80–104 µs.
   - **Full-tile-aligned writes are CHEAPER than single-pixel
     writes** (20–50 µs vs 40–200 µs across all algos): the
     aligned full-tile write skips the decode step because
     every pixel is being replaced — read-modify-write
     collapses to just write.
   - **Per-pixel rate amortizes with selection size.**  16-tile
     batched writes drop to <0.1 µs/pixel — comparable to
     uncompressed.

   **Practical guidance**: budget 50–200 µs per single-pixel
   touch on a compressed image (algorithm-dependent), so up to
   a few thousand single-pixel patches per second.  For bulk
   masking, align patches to whole tiles where possible.

   **Cross-tool dropped** (fitsio's `write(start=)` API can
   patch compressed images, and works fine standalone, but
   running it across an algorithm sweep in the same Python
   process triggers a cfitsio `free(): invalid next size`
   memory corruption — same shape as the macOS ffbinit issue
   noted under "CI: macOS fitsio workaround".  Subprocess
   isolation would work around it but adds complexity for
   limited value — the rustfits-self per-tile cost is the
   headline number users need).

   Documented in `docs/tutorial/performance.rst` under
   "Compressed-image `__setitem__` — per-tile re-encode tax".

7. ✅ **Fix: compressed-image checksum still materializes the
   full ndarray.**  Done.  Replaced `read_uncompressed_image_be_bytes`
   with `stream_uncompressed_image_be_checksum` in
   `hdu_image_compressed/checksum.rs`: walks the tile grid in
   tile-stripes (outer N-1 axes), decodes the G_last tiles per
   stripe, then emits image-rows in numpy-row-major by
   interleaving row segments from each tile in the stripe
   (FITS checksum is order-sensitive so tiles in the same
   tile-row have to be live simultaneously).  Peak working set
   = one tile-stripe of decoded bytes + one image-row scanline
   buffer; for typical FITS tile choices (per-row strips or
   sub-MB tiles) lands in the 1–10 MB range, comparable to the
   codebase's 1 MiB streaming-chunk convention.

   **Measured wins** on a (10 000 × 4 000) f4 GZIP_2 image
   (160 MB raw, 135 MB compressed): `add_checksum` peak rose
   only +38 MB (52 MB total) above baseline.  Old version
   would have allocated +320 MB (decoded ndarray + BE-byte
   buffer + numpy intermediates).  ~8× less RAM here, and the
   win scales with image size — a (100 k × 4 k) image would
   have gone from ~13 GB old to ~50 MB now.

8. ✅ **Random/scattered access on compressed 1-D.**  Done.
   `perf/perf-compressed-image-read-1d-scattered.py` runs 1000
   random 1k-row windows against a 64-tile 1-D f8 GZIP_2 file
   (537 MB raw, 15 MB compressed, healsparse-like data) under
   two cache regimes.

   **Two regimes (the choice a caller actually faces):**

   | Cache | rustfits | fitsio | rf vs fi | Why |
   |---|---|---|---|---|
   | default (rf=32 MB, fi=unbounded) | 5.34 s | 1.73 s | 0.32× SLOW | rf cache holds 4/64 tiles, thrashes on random pattern |
   | large (rf=528 MB, fi=unbounded) | 483 ms | 1.74 s | **3.60× faster** | both fully cache; rustfits wins on per-read overhead |

   **Findings:**
   - **rustfits's bounded LRU thrashes on random access when
     the cache is smaller than the working set.**  At default
     32 MB / 4 tiles vs 64 tiles touched, ~every read evicts
     something we still need; the workload becomes pure decode
     cost, ~1000 tile decodes per iter.
   - **fitsio's unbounded cache wins on small files** because
     it implicitly covers the whole working set with no user
     tuning.  But: there is no knob to bound it.  On a multi-
     GB compressed image, fitsio's cache would OOM (not
     induced in the bench — too dependent on machine RAM to
     reproduce reliably).
   - **At cache-comfortable, rustfits is 3.60× faster than
     fitsio** on per-read overhead — same shape as the
     chunked-read wins.
   - **There is no universally-good cache size.**  It's a
     memory-vs-speed knob the caller has to tune for their
     workload's locality + their RSS budget.  rustfits exposes
     `hdu.set_tile_cache_size(bytes)` so callers can pick
     deliberately; fitsio's unbounded default is fast when it
     fits and OOMs when it doesn't.

   Documented in the bench's docstring AND in
   `docs/tutorial/performance.rst` under "Scattered reads on
   compressed images — tune the tile cache".  The user-facing
   section leads with the two-row table, then explains the
   bounded-vs-unbounded cache trade-off (rustfits bounded
   degrades gracefully; fitsio unbounded OOMs on big files),
   gives the one-line `set_tile_cache_size` fix, and lists
   tuning rules of thumb (sequential/chunked → default fine;
   scattered+fits-in-RAM → size to working set; scattered+
   too-big → pick what you can afford).

9. **Remote read perf (http/https/ftp/ftps).**  Shipped but not
   benched.  Network IO dominates total time so the comparison
   is probably uninteresting until / unless a user asks.  How
   to check: serve a fixture via local `http.server`, time
   `rustfits.FITS("http://localhost/...")` end-to-end; compare
   to local-file open of the same file to isolate the
   download-then-open overhead from the parse cost.  Lowest
   priority of this batch; only worth doing if remote-read
   usage comes up.

10. ✅ **ZTABLE small-chunk append: ZTILELEN-collapses-when-
    nrows-zero bug.**  Done 2026-05-31.  Discovered the real
    root cause was NOT the partial-last-tile re-encode tax the
    TODO was framed around — it was a one-line bug in
    `create_table_hdu`.

    **The bug**: `create_table_hdu(nrows=0, compress=True[,
    ztilelen=K])` (the streaming-create pattern: declare an
    empty compressed table, then `append(chunk)` repeatedly)
    silently collapsed ZTILELEN to 1 regardless of the user's
    value.  Two code paths conspired:
    - `default_ztilelen` (`write_setup.rs`) short-circuited to
      1 when `nrows == 0`, instead of returning the cfitsio
      `~10 MB / row_width` cap.
    - `create_compressed_table_hdu_impl` (`fits.rs`) capped
      user-provided `ztilelen` by `nrows.max(1)`, which is 1
      when `nrows == 0`.

    **Impact**: with ZTILELEN=1, every appended row became its
    own single-row tile, each gzip-compressed independently.
    A `single_append(100_000 rows)` on a 4-col f4 schema
    produced **400,026 separate 24-byte gzip-header writes**
    (one per cell) — observable in `strace -c` as 4900× more
    `write()` syscalls than `write_table` for identical data.
    Measured cost: 3.9 s for the streaming-append vs 64 ms
    for `write_table` — a 61× slowdown that scaled with
    `N_rows × N_cols`.

    **The fix**: 2 lines.  `default_ztilelen(0, w)` now returns
    `cap.max(1)` (the cfitsio default for the row width);
    `create_compressed_table_hdu_impl` doesn't cap by nrows
    when nrows == 0.  Both file changes ship with 3 regression
    tests in `tests/test_table_compressed_append.py`
    (`test_explicit_ztilelen_preserved_when_nrows_zero`,
    `test_default_ztilelen_sensible_when_nrows_zero`,
    `test_streaming_create_then_append_uses_user_ztilelen`).

    **Result** (perf-table-compressed-append-chunks.py, 4-col f4
    schema, ZTILELEN=10_000, N=100_000):

    | chunk | chunk/tile | before | after |
    |---|---|---|---|
    | 100 | 0.01 | 112× | 49× |
    | 1000 | 0.1 | 80× | 5.5× |
    | 5000 | 0.5 | 77× | 1.6× |
    | 10000 | 1.0 | 76× | **1.01×** |
    | 20000 | 2.0 | 76× | 1.00× |

    At chunk ≥ ZTILELEN, append matches write_once exactly.
    The remaining slowdown at sub-tile chunks IS the original
    TODO's "partial-last-tile re-encode tax" — but now scoped
    to its real impact (5-50× at sub-tile sizes) rather than
    hidden behind the per-cell catastrophe.

    **The original "buffer in RAM" / "shadow raw bytes"
    approaches are NOT needed.**  The bug fix delivers the
    bulk of the win; the residual sub-tile re-encode cost is
    acceptable for typical streaming pipelines (use
    `ztilelen=` matched to chunk size for the cleanest path).
    Catalog-style benches (perf-table-append.py with the
    34-col 588-B-row schema): 14-15× pre-fix → 1.8-10× post-
    fix.

    Documented in `docs/tutorial/performance.rst` under
    "Incremental table builds" (existing section, refreshed
    numbers + post-fix note).  New bench
    `perf/perf-table-compressed-append-chunks.py` covers the
    full chunk/ZTILELEN sweep.

11. ✅ **Rewrite BINTABLE-VLA + ZIMAGE repack as streaming.**
    Done 2026-05-31 (both flavors).  All three repack flavors
    (ZTABLE, ZIMAGE, BINTABLE-VLA) now share the same streaming
    + staging implementation pattern with bounded ~50 MB peak
    RSS at any heap size.  Shared primitives in `src/common.rs`:
    `stream_copy_in_file` (chunked in-file copy) and
    `grow_file_to_at_least` (allocates staging room, shifting
    later HDUs forward when needed).  (2026-12:
    `grow_file_to_at_least` is gone; the staging room is now
    `HeapWriter`'s working space at the end of the file.  See
    "Working space" in `file-layout.md`.)

    | Flavor | Heap | Before | After |
    |---|---|---|---|
    | BINTABLE-VLA | 1 GB | 1.05 GB, 451 ms | **50 MB, 94 ms** (21× less RAM, 4.8× faster) |
    | ZIMAGE | 1.2 GB | 1.79 GB, 819 ms | **50 MB, 190 ms** (36× less RAM, 4.3× faster) |
    | ZTABLE | 1 GB | (already streaming) | 50 MB |

    Real-user motivation for the ZIMAGE port: an in-place
    modify-large-compressed-image workflow that needs `repack()`
    afterward without OOM on memory-constrained workers.  The
    BINTABLE-VLA port followed because the pattern was identical
    and the shared primitives were in place.

    Implementation pattern (identical across all three):
    - Read just the descriptor table (small).
    - Walk descriptors building a `MovePlan { old_off, length,
      new_off }` vector; rewrite each descriptor in main_buf
      in place.
    - Sort plans by `old_off`.
    - Fast path: if writes don't clobber unread regions
      (`new_off[i] + length[i] <= old_off[i+1]`), stream-copy
      live bytes in 1 MiB chunks straight from old → new
      positions in the heap.
    - Slow path: when fast-path safety fails (e.g. early-row
      cells with tiny `old_off` shift to higher `new_off`),
      `grow_file_to_at_least` allocates staging past the heap
      end (shifting trailing HDUs forward if non-last), copy
      live cells to staging, back-copy to final positions.
    - Write the updated descriptor table back.
    - Shrink the file extent (set_len for last HDU; backward
      tail-shift for non-last) — using `effective_current_hdu_end`
      which accounts for the slow-path post-grow extent.

    **Slow-path coverage caveat.**  The fast path covers the
    natural setitem orphan layout for ZTABLE and ZIMAGE
    (orphans at start, live cells at end → all live moves are
    backward, safe).  BINTABLE-VLA has the slow path exercised
    by the realistic test `test_repack_non_last_hdu_shifts_tail_backward`
    where some rows have small `old_off` (the initial write)
    and another row has a much larger `old_off` (10 setitems
    later) — sort + fast-path safety check fails for the
    early-row plans, and the slow path runs end-to-end.

    The slow-path fix included a subtle bug fix: the original
    plan called `set_len(target)` directly for staging, which
    would silently overwrite a trailing HDU's bytes on a
    non-last HDU.  `grow_file_to_at_least` is the correct
    primitive — it shifts trailing HDUs forward via
    `shift_file_tail_and_update_offsets` (atomically updating
    their `HduOffsets`).  Both ZIMAGE and BINTABLE-VLA slow
    paths use it now.  After the back-copy the shrink step
    uses `effective_current_hdu_end` (post-grow extent), not
    the original `current_hdu_end`, so the trailing HDU gets
    shifted backward from its post-stage position to its final
    one in a single shift.

    Tests: all 28 (9 BINTABLE-VLA + 11 ZIMAGE + 8 ZTABLE)
    pass — same correctness contract preserved across all
    three flavors.

12. ✅ **Compressed-image extend: sub-tile chunk re-encode tax.**
    Done 2026-05-31 via the `hdu.extending()` context manager.

    **The problem (surfaced by
    `perf/perf-compressed-image-extend-2d.py`):** with
    `chunk_rows < tile_rows`, every extend call decompresses
    the partial trailing tile, appends the new rows, and
    re-encodes the (now-larger) tile back to the heap.
    Measured **22.3× slower than write-once** at ½-tile chunks
    (50-row chunks into 100-row tiles), 7.7× at exact-tile
    chunks (per-call overhead floor), 1.5× at 10-tile chunks
    (genuinely competitive).

    **The fix: opt-in context manager** (`Path A` strict
    semantics; designed in conversation with the user — see
    the `hdu.extending()` discussion log).  Pattern:

    ```python
    with hdu.extending():
        for batch in batches:
            hdu.extend(batch)
    ```

    Inside the `with` block every `extend()` call appends its
    input to an in-memory buffer rather than touching disk.
    When the buffer crosses a soft **32 MB cap**
    (`MAX_PENDING_BYTES` in `hdu_image_compressed/extending.rs`),
    the largest tile-row-aligned slice drains via the existing
    extend code; any sub-tile residual stays buffered.  On
    `__exit__` (normal or exceptional) the residual drains —
    the only call that pays a partial-trailing-tile re-encode.

    Strict semantics: while in the context, ONLY `extend()` is
    permitted.  `read` / `__getitem__` / `write` / `__setitem__`
    / `repack` / `add_checksum` / `verify_checksum` raise
    `ValueError` (a `check_not_in_context` guard at the entry
    of each).  `FITS.close()` also raises if any HDU is still
    in a context — natural nested-with patterns never trigger
    this (Python guarantees inner `__exit__` runs first), but
    forgotten `__exit__()` in manual-handling code surfaces as
    an explicit error.

    **Bench result** (`perf/perf-compressed-image-extend-2d.py`,
    20 k × 4 k f4 GZIP_2 tile (100, cols)):

    | regime | extend (existing) | extending() | win |
    |---|---|---|---|
    | sub-tile (C=50, K=400) | 22.31× time, 454 MB | **1.26× time, 364 MB** | 18× faster, 1.7× LESS RAM than write-once |
    | exact-tile (C=100, K=200) | 7.70× time | 1.26× time | 6× faster |
    | multi-tile (C=1000, K=20) | 1.54× time | 1.15× time | 1.3× faster |

    The 32 MB cap is small enough that even a long streaming
    extend loop stays in a tight RAM budget AND fits many
    tiles per drain (a 1.6 MB tile → 20 tiles per drain on
    this bench → 10 drains total), amortizing the per-call
    extend overhead.  Peak RSS LESS than write-once because
    the cap bounds the buffer below what write-once needs.

    **Implementation.**  `src/hdu_image_compressed/extending.rs`
    (the buffer, the drain logic, the `ExtendContext` pyclass);
    routing in `src/hdu_image_compressed/hdu.rs::extend()`;
    guards in every other public data-touching pymethod;
    `FITS.close()` check in `src/fits.rs`.  No changes to
    `extend_compressed_image_data` itself — the buffer is a
    pure addition that hands off to existing code.

    **Tests.**  `tests/test_image_compressed_extending.py`
    (22 cases): round-trip equivalence at sub-tile / exact-tile
    / multi-tile chunks across Gzip1/Gzip2/Rice1, auto-flush on
    exception, mid-context drain firing under load, empty
    context no-op, all rejection paths (read/getitem/write/
    setitem/repack/checksum/nested/close), cross-tool astropy
    round-trip, unsigned-int trick.

    **ZTABLE follow-up shipped 2026-05-31** in a separate
    commit.  Same pattern, same 32 MB cap (now ZTILELEN-aligned
    drains), same strict semantics.  Method names on the table
    side are `appending()` (primary, mirrors the `append` verb)
    and `extending()` (symmetric alias for cross-type generic
    code).  Implementation in
    `src/hdu_table_compressed/extending.rs`; routing in
    `hdu_table_compressed/hdu.rs::append`; guards in every
    other public data-touching pymethod; `FITS.close()` check
    extended to also scan `CompressedTableHDU::pending`.

    Bench result (`perf/perf-table-compressed-append-chunks.py`,
    4×f4 schema, N=100,000, ZTILELEN=10,000):

    | chunk           | unbuffered `append` | `appending()` |
    |-----------------|---------------------|---------------|
    | 1% of tile      | 48.91× write-once   | **1.07×**     |
    | 10% of tile     | 5.40× write-once    | **1.00×**     |
    | 50% of tile     | 1.53× write-once    | 0.99×         |
    | 1 tile (exact)  | 1.02× write-once    | 1.00×         |
    | 2 tiles         | 1.01× write-once    | 0.99×         |

    The cap (a 16-byte row schema → 2 M rows per drain) means
    typical streaming pipelines do 0-1 mid-context drains plus
    one final residual drain at `__exit__`.

    Tests: `tests/test_table_compressed_appending.py` (18
    cases) — round-trip equivalence at sub-tile / exact-tile
    chunks across structured ndarray + dict + list+names input
    forms, `extending()` alias correctness, auto-flush on
    exception, mid-context drain firing under load, empty
    context no-op, all rejection paths.

    **Uncompressed no-op contexts shipped** (same commit-set,
    separate commit).  `ImageHDU.extending()`,
    `TableHDU.appending()`, and `TableHDU.extending()` (alias)
    all return a `NoopExtendContext` (in `src/common.rs`) that
    does nothing on enter / exit.  Pure API symmetry — generic
    code that iterates HDUs of mixed types can now write::

        for hdu in fits:
            with hdu.extending():
                for batch in batches:
                    hdu.extend(batch)

    and get the buffered-batched behavior on compressed HDUs
    and the no-op on uncompressed (via Python MRO; the
    `CompressedImageHDU.extending()` and
    `CompressedTableHDU.appending()` overrides shadow the
    parent's no-op).  Inside the no-op context, all operations
    (read, getitem, setitem, etc.) are unrestricted — only the
    real compressed contexts have the strict Path A semantics.
    Tests in `tests/test_hdu_extending_noop.py` (11 cases).

**Out of scope of this list but mentioned elsewhere in CLAUDE.md:**
- Write-side header-meta cache extension (the read-side cache
  Phases 1–5 are shipped; write paths still re-parse — deferred
  until measured to be hot).  See "Header-derived metadata
  caching" below.
- Byte-exact heap agreement with cfitsio on quantized floats —
  correctness/parity item, not perf.  Decoded values are
  bit-exact; raw heap bytes differ by qsort tie-breaking.  Not
  worth fixing absent a specific need.

## Header-derived metadata caching

**Status: all five phases shipped.  Some write-side paths still
re-parse; deferred until measured to be hot.**

| Phase | Scope | Status |
|---|---|---|
| 1 | Foundation: `cards_version` + `CardsWriteGuard` | ✅ Shipped |
| 2 | `CompressedImageHDU` cache (read / slice / accessors) | ✅ Shipped |
| 3 | `TableHDU` cache (read paths + accessors) | ✅ Shipped |
| 4 | `CompressedTableHDU` cache (setitem + accessors) | ✅ Shipped |
| 5 | `ImageHDU` cache (accessors + read paths) | ✅ Shipped |

**Measured outcome (Phase 2):** **40× faster than fitsio on
small-chunk compressed reads** (up from 24× before the cache),
on the 100k chunks × 1k rows benchmark.  The cache eliminates
~40% of per-call overhead by collapsing 8+ linear card scans per
slice call to one Mutex lock + Acquire load + Arc clone.  See
[docs/internal/perf-history.md](perf-history.md)
for the full fix-by-fix breakdown.

Other phases (3-5) were not benchmarked but follow the identical
shape — the win scales with how much parsing happened per call.
`TableHDU` likely benefits substantially on per-row workflows
because `parse_columns` does ~7 linear scans × N_columns.

**Why.**  After the four perf fixes above, the remaining ~15-20%
of slice-path time on small-chunks compressed reads is per-
`__getitem__` re-parsing of the same header fields:
`parse_compressed_image_shape`, `parse_string_keyword("ZCMPTYPE")`,
`parse_rice_params`, `parse_tile_shape`, `parse_hcompress_smooth`,
`find_data_columns`, `build_quant_context`, `parse_bscale_bzero`.
That's 8+ O(N_cards) linear scans per call for what is fixed
per-HDU metadata.  Profile shows `parse_string_keyword` at
17.81% of total on big-chunks, similar fraction on small-chunks.

The pattern recurs in EVERY HDU type, not just compressed images
— see the "Pattern recurrence" subsection below.

**Why we built it without caching originally.**  The "FITSHeader:
cards are the single source of truth" rule (see that section
above) deliberately rejects parsed-value caches on the public
`FITSHeader` API to avoid sync drift.  That rule is correct for
single-key lookups (`header["KEY"]`) where parse cost is
invisible.  It DOESN'T account for derived structures (table
schema, compressed-image tile layout, etc.) used in tight
public-method loops, where parse-derive cost is orders of
magnitude bigger than a single key lookup.

The proposed cache is for **derived structures**, NOT individual
keys.  The cards Vec stays the source of truth; the cache is a
memoization keyed by a version counter that bumps on any
mutation.  This is structurally simpler than the per-key cache
the FITSHeader rule warns about — invalidation is "have the
cards mutated since the last fill?" not per-field.

**Design.**

```rust
// On the base HDU: a version counter that bumps every time
// cards are mutated.  Lives in `Arc<AtomicU64>` so all HDU views
// of the file share the same counter.
struct HDU {
    cards_version: Arc<AtomicU64>,
    // ... existing fields
}

// Per-HDU-type meta struct holding everything currently
// re-parsed every __getitem__.  Wrapped in Arc so cache hits
// return a cheap clone, not a deep copy.
struct CompressedImageMeta {
    zbitpix: i32,
    image_shape: Vec<u64>,
    tile_shape: Vec<u64>,
    algorithm: CompressionAlgorithm,
    cols: DataColumns,
    quant: Option<QuantContext>,
    blocksize: u32,
    bytepix: u32,
    smooth: bool,
    bscale_bzero: (Option<f64>, Option<f64>),
    naxis1: u64,
    naxis2: u64,
    theap: u64,
}

// On each HDU subclass: a Mutex-protected cached
// (version, Arc<Meta>) pair.  None on first access; populated
// lazily.
struct CompressedImageHDU {
    meta_cache: Arc<Mutex<Option<(u64, Arc<CompressedImageMeta>)>>>,
    // ... existing fields
}

impl CompressedImageHDU {
    fn meta(&self, py: Python) -> PyResult<Arc<CompressedImageMeta>> {
        let cur_version = self.cards_version.load(Ordering::Acquire);
        {
            let cache = self.meta_cache.lock();
            if let Some((v, m)) = &*cache {
                if *v == cur_version { return Ok(m.clone()); }
            }
        }
        // Cold path: re-parse + cache.
        let cards = self.header_snapshot()?;
        let m = Arc::new(parse_compressed_image_meta(&cards)?);
        let mut cache = self.meta_cache.lock();
        *cache = Some((cur_version, m.clone()));
        Ok(m)
    }
}
```

Hot path: one Mutex lock + integer compare + Arc clone.  Cold
path (first call OR after mutation): the existing parse code.

**Mutation discipline.**  Every code path that mutates the cards
Vec must call `bump_cards_version()` on the HDU's
`cards_version`.  Mutation surface (today):

- `header.rs::rewrite_header_to_disk` — every FITSHeader
  mutation goes through this.
- `hdu_table::edit::insert_column` / `delete_column` — direct
  card-Vec mutations + header rewrite.
- Internal structural updates in `hdu_image.rs::ImageHDU::extend`
  (NAXISn card update), `hdu_table::write_*` (NAXIS2/PCOUNT
  card updates), `hdu_image_compressed/` (NAXIS2/PCOUNT/
  ZNAXIS<last> card updates), `hdu_table_compressed/`
  (similar).
- `checksum.rs::compressed_table_add_*` etc.

Suggested helper:

```rust
// On HDU; called by every code path that mutates cards.
fn bump_cards_version(&self) {
    self.cards_version.fetch_add(1, Ordering::AcqRel);
}
```

Audit pass: grep for `set_card_for_key`, `delete_card_for_key`,
`apply_setitem`, `append_commentary_to_cards`, direct
`cards.clone()`/`cards.push()` patterns; ensure each followed
by a `bump_cards_version()` call.  Debug-only safety net: a
`debug_assert!` in the cache fill path that computes a hash
of the cards Vec and compares to the last-cached hash; if
they differ but version matches, panic with a clear "missing
bump_cards_version() call" message.

**Pattern recurrence — what to cache, per HDU type.**

| HDU type | Per-call re-parse cost | Cached struct |
|---|---|---|
| `CompressedImageHDU` | ~15-20% of slice path (measured) | `CompressedImageMeta` (above) |
| `ImageHDU` | similar pattern, single-shot reads make it less hot | `ImageMeta` (BITPIX, shape, BSCALE, BZERO, BLANK) |
| `TableHDU` | `parse_columns` does ~6 scans × N_columns per call — likely the biggest unmeasured beneficiary | `TableMeta` (columns Vec, row_width, heap layout) |
| `CompressedTableHDU` | both `TableHDU` overhead PLUS Z-prefix parse PLUS `synthesize_uncompressed_cards` per call | `CompressedTableMeta` (compression algos + everything `TableMeta` has) |
| `AsciiTableHDU` | same shape as `TableHDU` | `AsciiTableMeta` |

For tables especially, `parse_columns`' per-column 6 scans means
a 100-column table does 600 O(N_cards) scans per `read()` /
`__getitem__` / `__setitem__` / etc.  Nobody's profiled this,
but it's almost certainly hot for any per-row workload.

**Phase outcomes.**

1. ✅ **Foundation** (`b36a864`).  `cards_version: Arc<AtomicU64>`
   on `HDU`, shared with every `FITSHeader` view.
   `CardsWriteGuard` with consuming `commit(new_cards)` and no
   `DerefMut` → impossible to mutate without bumping the version.
   No `bump_cards_version()` free helper was needed — the guard's
   `commit` does it; the compile-time guarantee replaced the
   "audit every mutation path" plan in the original design.
2. ✅ **`CompressedImageHDU` cache** (`c021a35`, `935b9a6`).
   `CompressedImageMeta` cached as
   `Arc<Mutex<Option<(u64, Arc<CompressedImageMeta>)>>>` on the
   HDU; `meta(&self, super_)` accessor.  Wired into
   `slice_compressed_image` + `read_compressed_image_data` (the
   `.read()` + checksum path) + every accessor (`shape`, `dtype`,
   `bitpix`, `ndim`, `size`, `__len__`, `n_tiles`, `__repr__`).
   Three private structs renamed for cross-module clarity now
   that they appear in the `pub(crate)` Meta API: `ColumnInfo` →
   `ZimageColumnInfo`, `DataColumns` → `ZimageDataColumns`,
   `QuantContext` → `ZimageQuantContext`.  Helper
   `compute_blank_mask_from_value` (in `hdu_image.rs`) replaces
   the card-parsing variants so the cached `meta.zblank` flows
   straight through.  **Measured: 40× faster than fitsio on the
   small-chunks slice benchmark, up from 24×.**  Write side
   (`write_compressed_image_data`, `extend_compressed_image_data`,
   `setitem_compressed_image`, `repack_compressed_heap`) still
   re-parses — deferred (writes are rare; refactoring is invasive
   because the helpers also call `unwrap_masked_input` /
   `normalize_input_dtype` which carry their own header parsing).
3. ✅ **`TableHDU` cache** (`ba70eb2`).  `TableMeta` (nrows /
   row_width / theap / columns) cached on `TableHDU`.  `read_table`
   and `read_one_column` refactored to take `&TableMeta` instead
   of `&[String]`.  Accessors (`nrows`, `__len__`, `ncols`,
   `dtype`, `colnames`, `units`, `__repr__`) routed through meta.
   `TableHDU::new_empty_cache()` factory exposed for the
   `CompressedTableHDU` PyClassInitializer chain.  Write paths
   (`write`, `append`, `__setitem__`, `insert_column`,
   `delete_column`, `repack`) still re-parse via `parse_columns`
   — deferred.
4. ✅ **`CompressedTableHDU` cache** (`0bc6c5b`).  Existing
   `CompressedTableMeta` (created for `__setitem__` paths)
   promoted to a cached field with the same shape as the other
   three.  `parse_compressed_table_meta` runs
   `synthesize_uncompressed_cards` first so `parse_columns` sees
   the original schema instead of the on-disk
   `TFORMn='1QB(...)'` + preserved `TDIMn` cards (which would
   trip on TDIM-on-VLA).  `data_offset` dropped from the meta
   (an earlier-HDU grow can shift it — caching would silently
   regress); callers fetch it fresh.  The Phase-3-era `ncols`
   workaround (direct TFIELDS parse, needed because
   `TableHDU.meta()` can't handle compressed cards) gone — Phase
   4's `meta()?.columns.len()` works naturally.
5. ✅ **`ImageHDU` cache** (`7ce3a83`, `8bfff7d`).  `ImageMeta`
   (bitpix / shape / bscale / bzero / blank) cached on
   `ImageHDU` (was a unit struct).  All 7 accessors routed
   through meta; `read_image_data` and `read_image_slice` take
   `&ImageMeta` instead of `&[String]`.  Lax parsing (NAXIS=0
   yields empty shape) keeps the accessor "never crash on
   primary HDU" contract intact — the strict NAXIS=0 check
   that `parse_image_hdu_shape` used to do is now done by the
   read helpers explicitly.  Write paths
   (`write_image_data`, `write_image_slice`, `extend`) still
   re-parse — deferred for the same reason as the table side
   (`unwrap_masked_input` + `normalize_input_dtype` carry their
   own parsing).

Five phases were independently landable and testable.  Foundation
(phase 1) was the only structurally interesting one; the others
applied the same pattern.

**Risks.**

- ~~**Forgotten bump in a mutation path**~~ — eliminated by
  Phase 1's `CardsWriteGuard` design: the type system makes
  `*guard = new_cards` impossible (no `DerefMut`), and the only
  mutation path (`commit`) always bumps.  New mutation sites
  pick up the bump automatically by going through
  `cards_write_lock()`.
- **Mutex contention** — only the lock is per-call; the parse
  is amortized.  Should be invisible vs the slice work.  If it
  ever shows up, switch to `parking_lot::Mutex` or `RwLock`.
- **Mutation of one HDU's header invalidating another HDU's
  cache** — shouldn't happen (each HDU has its own
  `cards_version`); FITS headers belong to one HDU.  Note: the
  `Arc<AtomicU64>` is shared between an HDU and any
  `FITSHeader`/`FITSHeaderEdit` views of that HDU's header
  (those views mutate THIS HDU's cards, so they must bump THIS
  counter).  Cross-HDU header copies via `update()` go through
  the destination HDU's own mutation path, so they bump the
  destination's counter naturally.

**Out of scope (don't get sidetracked).**

- Generic key→value parsed-cache on FITSHeader's public API
  (the "single source of truth" rule above explicitly rejects
  this; it's a different design and a different risk profile).
- SIMD-vectorizing the unshuffle/shuffle loops.  Maybe later,
  but the remaining `unshuffle` cost at 10.79% on small chunks
  is the algorithmic loop itself, not allocator overhead.
  Different kind of work.
- Adding the `numpy` Rust crate dep.  We chose the direct-write
  approach to avoid it; the header cache doesn't change that
  decision.

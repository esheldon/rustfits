# CI — job layout, macOS fitsio workaround, Windows leg, macOS flake history

*Extracted from `CLAUDE.md` to keep the always-loaded file lean.
Read this when editing `.github/workflows/` or triaging a platform-specific CI failure.  `CLAUDE.md` carries the short summary + a pointer here.
Section cross-references ("above" / "below" / "see the X section")
may point at a sibling file in `docs/internal/` — the doc map in
`CLAUDE.md` says where each section lives.*

## CI jobs

`.github/workflows/ci.yml` runs six jobs:
1. `lint` — `ruff format --check` + `ruff check`.
2. `rust-test` — installs Python via `setup-python` (needed
   so the wrapper can resolve libpython) and runs
   `tools/cargo-test.sh`.  Also runs `cargo metadata --locked`
   first (sub-second, no compile) — fails the PR if Cargo.lock
   is out of sync with Cargo.toml, the "version bump committed
   only Cargo.toml" drift that otherwise surfaces only in a
   downstream `--locked` build.
3. `test` matrix — {ubuntu-latest, macos-latest} × {py3.12,
   py3.14}, plus two single-version `include` legs: `macos-13`
   (Intel x86_64) and `ubuntu-24.04-arm` (native aarch64),
   both × py3.12.  Full conda env from the requirements files
   + `maturin develop` + `pytest`.  macOS legs additionally
   source-build fitsio via pip — see "CI: macOS fitsio
   workaround" below.
4. `test-windows` — windows-latest, py3.12, full pytest with
   fitsio-dependent tests skipping individually — see "CI:
   Windows testing" below.
5. `docs` — Sphinx `-W` build (autodoc imports rustfits; a new
   warning is a hard failure — catches broken cross-refs / rst
   errors before they reach readthedocs).
6. `coverage` — single ubuntu/py3.12 leg, uploads Python +
   Rust coverage to codecov via `cargo-llvm-cov`.

The wheel jobs in `release.yml` build with `--locked` (2026-07),
so release artifacts are provably built from the committed
dependency resolution; the sdist job isn't (`maturin sdist` has
no cargo build), but publish requires every wheel job, so a
stale lock can't reach PyPI.  Local dev stays `--locked`-free —
the auto-sync on `maturin develop` is what writes Cargo.lock
after a version bump (commit Cargo.toml + Cargo.lock together;
see the bump procedure note in the memory file).


## CI: macOS fitsio workaround

The test matrix runs `{ubuntu-latest, macos-latest} x
{python 3.12, 3.14}` plus the `macos-13` (Intel) and
`ubuntu-24.04-arm` (aarch64) single-version legs.  On macOS,
conda-forge's fitsio/cfitsio binary crashes with a libmalloc
bad-free inside cfitsio's `ffbinit` on the first test that
writes a compressed-image fixture
(`PyFITSObject_create_image_hdu` path).  Both py3.12 and
py3.14 hit it, so it's the conda-forge build, not the Python
version.  rustfits CI works around it by replacing the broken
conda binary with a pip source build on the macOS legs only:

```yaml
- name: Replace conda-forge fitsio with source build (macOS)
  if: startsWith(matrix.os, 'macos')   # arm64 macos-latest + Intel macos-13
  shell: bash -el {0}
  run: |
    pip install --force-reinstall --no-deps --no-binary=fitsio fitsio
```

The `startsWith` (not `== 'macos-latest'`) is load-bearing:
it covers BOTH the arm64 `macos-latest` and the Intel
`macos-13` leg, so neither runs the broken conda binary.
This matches fitsio's own CI (which source-builds on every
leg — see `~/git/fitsio/.github/workflows/tests.yml`).  Linux
keeps the fast conda install.  When upstream conda-forge
fitsio is fixed, the macOS pip step can be removed.  First
test to abort with the conda binary was
`tests/test_image_compressed_accessors.py`'s
`test_other_compression_types_dispatched`.

## CI: Windows testing (wired 2026-06-29 — `test-windows` job)

The `wheels` workflow builds + releases a **Windows x64
wheel**.  Until 2026-06-29 `ci.yml` had **no Windows test leg**
— the shipped wheel had zero runtime coverage.  It now has a
`test-windows` job (windows-latest, py3.12).  The
aarch64-linux leg (added alongside its wheel) closed the
analogous gap on arm Linux; Windows was the remaining
"ship-but-don't-test" target and the higher-risk one, because
it has genuinely platform-specific FS surface the Rust code
touches: file locking via `lock_file`, the atomic
temp-file-and-rename in the `.gz` write-back (`gzip_write_back`
in `fits.rs`), `shift_file_tail_*`, and path handling.

**The job (`test-windows` in `ci.yml`).**  Separate job, not a
matrix entry, because the steps diverge from the shared `test`
job: (1) `ilammy/setup-nasm@v1` (ring's rustls asm needs nasm
on windows-msvc — same action the wheels `windows` job uses);
(2) deps installed from `conda-requirements.txt` + a
`grep -vi '^fitsio' conda-test-requirements.txt` filtered list
(conda-forge has no win-64 fitsio; filtering the file keeps the
dep set in sync automatically rather than hardcoding it); (3)
no macOS fitsio source-build step.  Otherwise the same
micromamba + `maturin develop` + `pytest` shape (the Rust side
already compiles on Windows — the wheels job proves it).

**First-run caveat.**  This leg was authored without a local
windows-msvc box to validate against; the no-fitsio behavior
was verified by simulation on Linux (`sys.modules['fitsio'] =
None` + `shutil.which('fpack'/'funpack') -> None` → 0 failed).
Genuinely platform-specific behavior (the aioftp FTP-server
test's asyncio event loop on Windows, file-locking semantics)
can only be confirmed by a real run.  The known POSIX-only
tests are already guarded: the three chmod-based
failure-injection tests in `test_fits_gz.py` carry
`@_skip_on_windows` (`sys.platform == "win32"`) because Windows
doesn't enforce `chmod(0o500)` on a directory.

**First real run (2026-06-30): 8 failures, all one root cause —
astropy memmap, NOT rustfits.**  Result was 8 failed / 2139
passed / 57 skipped.  Every rustfits FS path (file locking, the
`.gz` atomic temp+rename, `shift_file_tail`, mem/disk round-trip)
PASSED — rustfits's own Windows behavior is sound; `close()`
releases the OS handle so a `tempfile.TemporaryDirectory()` is
removable right after.  The 8 failures were all
`test_astropy_*` table cross-reads that bind `hdul[1].data` to a
local: `astropy.io.fits.open()` memory-maps by default, the bound
view keeps the OS handle open past the `with` block, and Windows
can't delete a still-open file, so the temp-dir cleanup raised
`PermissionError: [WinError 32]`.  (Unix unlinks open files, so
it's invisible there.)  Fixed centrally in `tests/conftest.py`:
on `win32` it sets `astropy.io.fits.conf.use_memmap = False`
(loads data into RAM, identical values/dtypes, handle released on
close).  One place, Windows-only, covers current + future astropy
cross-reads.  Verified the 8 pass on Linux with memmap forced off
(values unchanged).

**Why it's not a one-line matrix add — the blocker:**

- `conda-test-requirements.txt` hard-requires `fitsio`, which
  has **no win-64 conda-forge build** (its bundled cfitsio uses
  a Unix build system; fitsio's own CI is Linux + macOS only).
  So `micromamba install --file conda-test-requirements.txt`
  won't solve on Windows, and the macOS-style `pip ...
  --no-binary=fitsio` source build won't work there either.
- The test suite uses `fitsio` for two distinct purposes, and
  only one of them is a real Windows blocker:
  - **fixture-writer (incidental).**  A handful of pure-rustfits
    open/parse tests used fitsio only to *build* the input file.
    These don't need a FITS writer at runtime — the inputs are
    now committed under `tests/data/` (cfitsio-produced reference
    bytes, frozen; regenerate via `tests/data/regenerate.py`) and
    read with `shutil.copy`.  Done for `test_fits_open.py` +
    `test_fits_open_multi.py` (2026-06-29); these run on a
    no-fitsio platform unchanged.  Any future "fitsio is just the
    fixture-writer" case should follow the same pattern, not a
    skip.
  - **cross-tool agreement (genuine).**  Tests that assert
    byte-for-byte agreement with fitsio (and the ZTABLE suite,
    which also shells out to `fpack`/`funpack`) genuinely need
    fitsio + cfitsio CLIs at runtime.  These can't run on Windows
    and must skip there.

  State of the guards (as of 2026-06-29): **zero** hard
  module-level `import fitsio` remain, and **zero unguarded
  function-local imports** remain either.  The guard scheme:
  - Files where EVERY test needs the fitsio+fpack fixture (the
    read-side `test_table_compressed_{accessors,read,read_slice,
    read_vla}.py`, plus the ~16 image-compressed read/write
    files) carry a module-level
    `fitsio = pytest.importorskip("fitsio")` → whole module skips
    at collection.  ~24 files total.
  - MIXED files (mostly pure-rustfits ztable write/setitem/
    append/repack, with one `test_funpack_*` cross-verify test)
    use a per-test guard: the funpack test is
    `@skipif(not _have_funpack())` AND its body does
    `fitsio = pytest.importorskip("fitsio")` (belt-and-suspenders
    — the funpack-CLI skip fires first on Windows; the
    importorskip covers the funpack-present-but-fitsio-absent
    edge).  The pure-rustfits tests in these files RUN on
    Windows.
  - `test_fits_gz.py` / `test_fits_mem.py`: the FS-surface tests
    (gz write-back, atomic temp+rename, taint, mem round-trip)
    RUN; only the 2-3 explicit fitsio cross-tool tests carry a
    per-test `importorskip`.
  - ~4 files use the older `_have_fitsio()` try/except + `@skipif`
    pattern; equivalent effect.

  Verified by running the whole compressed-table + gz + mem
  subset with `sys.modules['fitsio'] = None` AND
  `shutil.which('fpack'/'funpack') -> None` (a faithful Windows
  simulation): **0 failed, 0 errored** — the pure-rustfits tests
  pass, the cross-tool tests skip with correct reasons.

**What shipped — the "full suite, fitsio-free" approach.**  The
guards above make the suite green on a no-fitsio platform, so the
`test-windows` job runs the FULL `pytest` (not a smoke script).
The fitsio cross-checks skip individually via the per-test /
module-level `importorskip` (NOT whole-file via a
`collect_ignore` list, which would drop e.g. the gz atomic-rename
coverage in `test_fits_gz.py` just because two tests in it touch
fitsio).  What runs is the Windows-critical FS surface.

The rejected alternative was **build + smoke only** (`maturin
develop` + a tiny inline write/read script, no pytest) — lower
effort but it doesn't exercise the FS paths that are the actual
Windows risk, so it wasn't worth shipping.

**If the first Windows run is red**, triage by category:
- A POSIX-semantics test that can't hold on Windows (more chmod /
  permission / locking injection) → add `@_skip_on_windows` with
  a reason, the way the three `test_fits_gz.py` chmod tests are
  marked.
- aioftp (`test_fits_ftp.py`) failing on the Windows asyncio
  event loop → either set a SelectorEventLoop policy in that
  test's server thread or `importorskip`/skip the FTP-server
  tests on Windows.
- A real rustfits bug on Windows (locking, path handling, the
  `.gz` temp+rename) → that's the leg doing its job; fix the Rust
  side.

Either way, the fitsio (and any fitsio/cfitsio cross-check)
tests can't run on Windows, so Windows coverage is
rustfits-vs-rustfits + astropy-vs-rustfits only (astropy DOES
have win-64 builds, so those cross-checks can stay).  That's
fine — the point of a Windows leg is the rustfits FS / locking
/ path code, not cross-tool byte agreement, which is
arch/OS-independent and already covered on Linux + macOS.

## macOS CI flakes — resolved 2026-06-01 (fitsio PLIO_1)

Branch `macos-heap-hunt` was opened on a presumed
rustfits-side heap-corruption bug (~50% hit rate on full
macOS pytest runs, originally reported with crash sites in
`rustfits::header::card_string` downstream of
`FITS::create_compressed_image_hdu_impl`).  The Phase 1b
diagnostic (per-file isolation pass on macOS — every
`tests/test_*.py` in its own pytest process, twice through)
ran on two consecutive commits and surfaced ONE failing file
both times: `tests/test_image_compressed_accessors.py`, both
runs crashing at the same exact line
(`test_other_compression_types_dispatched[PLIO_1-PLIO_1]`,
line 351 of that file).

Crash signature is bare `Fatal Python error: Aborted` with
the call stack ENTIRELY inside fitsio (cfitsio C extension
via `fitsio._fitsio_wrap.create_image_hdu`), not rustfits —
and NO `nanov2_guard_corruption_detected` line.  So this is
a **different** bug from the one originally described:
fitsio's source-built cfitsio crashing intermittently on
`compress="PLIO_1"` with default qlevel on macOS py3.12 only
(py3.14 unaffected).  The companion read-side test in
`tests/test_image_compressed_read_plio.py` uses
`compress="PLIO"` + explicit `qlevel=None` and works fine,
suggesting the bug is in fitsio's specific PLIO_1 +
default-qlevel write path.

**Mitigation shipped.**  `tests/test_image_compressed_accessors.py`
gained a `_SKIP_FITSIO_PLIO_ON_MACOS` mark on just the PLIO_1
parametrize case of `test_other_compression_types_dispatched`.
GZIP_1 and GZIP_2 still run there; PLIO read coverage on
macOS is preserved by `test_image_compressed_read_plio.py`
(uses the non-crashing fitsio code path).  The per-file
isolation diagnostic step in `.github/workflows/ci.yml` was
reverted to a plain `pytest` after this fix landed — the
diagnostic was specifically built to hunt this flake and has
done its job.

**What remains unverified.**  The original
`nanov2_guard_corruption_detected` signature (with rustfits
frames) was never reproduced in the diagnostic CI output we
collected.  Two possibilities: (a) the earlier report was
actually the same fitsio PLIO_1 crash, misread because the
crash output was interleaved with neighboring test logs in
the full-suite run; (b) a separate latent issue that the
per-file isolation accidentally suppressed by breaking
cross-test heap state.  If the rustfits-frame signature
reappears in normal pytest on macOS after this mitigation
lands, reopen the hunt — code paths worth auditing in that
case:

- `src/hdu_image_compressed/extending.rs` (the buffered
  context — Phase 12 of perf work, relatively new code).
- `src/hdu_image_compressed/write.rs` partial-last-tile
  merge path (decode → append → re-encode in place, lots
  of buffer arithmetic).
- `src/common.rs` `RawBuffer` (Py_buffer wrapper —
  release-on-drop timing under buffer protocol).
- Any `unsafe` block in the compressed-image write/extend
  path doing pointer math or `align_to`.

Escalation if a rustfits-frame crash reappears: sanitizer
build — Rust nightly + `-Zsanitizer=address`, macOS arm64,
`maturin develop` with the sanitizer RUSTFLAGS.  Higher
setup cost; catches use-after-free / heap overrun at the
write site directly.

**`python-gil` pin in ci.yml is inert but kept.**  Earlier
ruled out as the cause: failing/passing runs both installed
`python 3.14.5 h4c637c5_100_cp314` (no `_cp314t` free-
threading suffix) and the maturin wheel was built
`cp314-cp314`.  Pin is harmless and explicit about intent;
leaving in place.

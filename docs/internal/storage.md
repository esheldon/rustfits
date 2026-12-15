# Storage drivers — in-memory files, gzip, file:// URLs, EFS

*Extracted from `CLAUDE.md` to keep the always-loaded file lean.
Read this when working on `enum Storage`, `mem://`, `.gz` read/write-back, `from_bytes`/`to_bytes`, or filename parsing.  `CLAUDE.md` carries the short summary + a pointer here.
Section cross-references ("above" / "below" / "see the X section")
may point at a sibling file in `docs/internal/` — the doc map in
`CLAUDE.md` says where each section lives.*

## In-memory files + the storage-driver abstraction — roadmap

cfitsio's `mem://` driver opens a FITS file entirely in RAM (create,
manipulate, extract bytes — no disk).  Supporting it in rustfits is
the same architectural work as cfitsio's *whole* driver set, so this
roadmap is scoped as "the storage abstraction" rather than just the
mem case.

**Status: the seam + Mem/gzip read backends shipped (2026-05-28).**

| Piece | Status |
|---|---|
| Storage seam (`FileHandle` over `enum Storage`) | ✅ Shipped |
| `Disk` backend (`file://`) | ✅ Shipped |
| `Mem` backend + `mem://` / `memkeep://` + `to_bytes`/`from_bytes` | ✅ Shipped |
| Whole-file `.gz` **read** (gunzip-on-open → `Mem`) | ✅ Shipped |
| Whole-file `.gz` **write-back** (recompress-on-close) | ✅ Shipped |
| `.Z`/`.zip` whole-file codecs | ⬜ Sketched below |
| `stdin://` / `stdout://`, `shmem://` | ⬜ Sketched below |
| `http`/`https`/`ftp`/`ftps` **download** read (→ `Mem`) | ✅ Shipped |
| `http`/`https` **ranged** reads (`Storage::HttpRange`) | ✅ Shipped |
| `root`/`gsiftp` | ⬜ See "Remote file reads" roadmap |

**Gzip read + write-back (shipped).**  A path with a `.gz` extension
(case-insensitive, detected by `is_gz_path` in `fits.rs`) is gunzipped
whole into a `Storage::Mem` buffer at open via
`flate2::read::MultiGzDecoder`, then parsed like any in-memory file.
**MultiGzDecoder, not GzDecoder** — a multi-member gzip stream (valid
per the spec; produced by concatenation/`pigz`/appended writes) is
decoded in full rather than silently truncated to its first member;
this is load-bearing for write-back (a single-member read would
recompress only the first member over the whole file on close,
destroying the rest).  Decompressed file lives in RAM (gzip isn't
seekable; FITS needs random access) — same caveat as `mem://`.
`to_bytes()` returns the decompressed bytes.

Writable modes are supported.  At **open** the target is opened with
the *same* `OpenOptions` the plain-disk branch uses for that mode, so
creation/truncation and permission/path errors surface at construction
rather than being deferred to the close-time write-back: `r+` opens
read+write (must exist, must be writable — matches plain `r+`) and
gunzips it into the `Mem` buffer; `w+` does `create+truncate+write`,
so the file exists/claimed on disk immediately (0 bytes until the
close write-back replaces it), then starts from an empty buffer.  Both
set the `gz_writeback: bool` flag on `FITS`.

On `close()` the storage is taken out of the handle (releasing the
file mutex **before** any compression — holding it across `py.detach`
would deadlock), and **only if the buffer is dirty** (see below) the
bytes are moved out zero-copy via `Storage::into_vec` and streamed
through a `flate2::write::GzEncoder` (`Compression::default()` = level
6) by `gzip_write_back` with the GIL released via `py.detach`.

`gzip_write_back(filename, raw, fsync)` is **atomic**: it writes a
sibling temp file (`.<name>.rustfits-tmp.<pid>.<n>`, counter
`GZ_TMP_COUNTER` for intra-process uniqueness) in the target's own
directory, then `rename`s it over the target.  A failure part-way
(ENOSPC, I/O error, unwritable dir) therefore leaves the **original
file completely intact** — there is no in-place truncate — and the
partial temp is removed.  `fsync=false` for `close()` (matches "close
does NOT fsync"); `fsync=true` for `sync()`.

**Dirty tracking (`MemStore`).**  `Storage::Mem` carries a `dirty`
bool set by any `Write::write`/`set_len` (reads/seeks don't touch it).
A `.gz` opened `r+` and only **read** is therefore left untouched on
disk at close — no needless recompress / inode / mtime churn.  This is
the single seam every gz mutation funnels through, so no per-write-site
bookkeeping is needed.  `is_dirty` / `mark_clean` / `mark_dirty` on
`Storage` drive it.

**`sync()`** on a writable `.gz`: snapshots the dirty buffer under the
lock + `mark_clean`, releases the lock, then `gzip_write_back(...,
fsync=true)` (durable mid-session), so a subsequent `close()` skips the
redundant rewrite.  No-op when clean.  On write failure it re-`mark_dirty`s
so the pending mutation isn't dropped.

**`Drop for FITS`** is a best-effort finalizer: a writable `.gz` that
the user forgot to `close()` is still flushed when the object is GC'd
(without it, the RAM-only bytes would be silently lost on normal exit,
unlike a page-cache-backed plain file).  Pure-Rust (locks the mutex
directly, no GIL / no `py.detach`) so it's safe during interpreter
shutdown; errors are swallowed but the atomic temp+rename keeps the
original intact; skips when already closed (`None`) or clean.

**Taint guard.**  All three persistence paths (`close()`, `sync()`,
`Drop`) call `gz_writeback_taint_check` (Drop checks the flag inline,
since it can't return) and decline to persist when the file is tainted
— an earlier mid-write failure left the in-memory buffer inconsistent,
so writing it back would bake the divergence into the `.gz`.  The
atomic write means the existing on-disk file is left intact; the user
reopens to recover.  This is belt-and-suspenders for the Mem backend
(a `Cursor<Vec<u8>>` write can't fail partway, so a gz buffer is
essentially never tainted), but it guards the invariant.

A double `close()` is a clean no-op even after a *failed* write-back:
the storage is taken (handle reads closed) before the write, so the
retry finds `None`.  `from_bytes`/`mem://` files never set the flag.
Only gzip (`.gz`); `.Z` (LZW) and `.zip` are out of scope (different
codecs).  Tests: `tests/test_fits_gz.py` (34 cases — read incl.
multi-member; write-back; atomic-failure-preserves-original;
no-temp-litter; open-time create/permission errors; dirty-skip via
inode checks; `sync()` mid-session durability + no-op-when-clean;
`Drop` flush-on-forgotten-close + no-op-when-clean; close/sync refuse a
tainted buffer).

The seam is realized as an **`enum Storage`** (in `common.rs`), NOT
`Box<dyn FitsStorage>` — see "The shape (as built)" below for the
decision.  The remaining rows below stay as design notes; they all
plug into the same `enum Storage` (a new variant each) or, for the
non-enumerable lazy backends, would be the moment to revisit `dyn`.
Tests for the shipped part: `tests/test_fits_mem.py`.

### The obstacle (shared with remote range-reads) — RESOLVED

`common.rs`'s `FileHandle` used to be `Arc<Mutex<Option<std::fs::File>>>`,
hardcoding the on-disk file.  In-memory needed that source abstracted,
and — unlike the read-only remote-download case — mem must support
**read AND write** (creating a FITS in RAM and extracting the bytes
is the primary use case).  So this was the *more complete*
abstraction, and now that it exists it also unlocks the remote
range-read flavor (#2 in the "Remote file reads" roadmap above) — one
refactor, multiple features.  `FileHandle` is now
`Arc<Mutex<Option<Storage>>>`; the rest of this section is the design
rationale, kept for the remaining (unshipped) backends.

### Why it's tractable

A survey of `src/` (2026-05) found ~350 direct I/O calls across 20
files, but the overwhelming majority are `std::io` *trait* methods —
`seek` (108), `write_all` (74), `flush` (45), `read_exact` (42),
`read` (31) — which `std::io::Cursor<Vec<u8>>` already implements.
Only `set_len` (23), `metadata().len()` (23), and `sync_all` (1) are
`std::fs::File`-specific.  So most call sites compile unchanged
against the abstracted handle; only the File-specific sites got
mechanically rewritten.

**Played out as predicted:** the ~30 `guard.as_mut()` sites needed
zero changes (they just yield `&mut Storage` now); the rewrite was 24
`metadata().len()`→`len()`, 2 `sync_all`→`sync`, and 5 helper-fn
signatures (`&mut std::fs::File`→`&mut Storage`).  Behavior-preserving
— the full suite was unchanged after the seam landed.

### The shape (as built)

The original sketch was a `trait FitsStorage: Read + Write + Seek +
Send` with `Box<dyn FitsStorage>`.  **What shipped is the enum
alternative** the sketch named — chosen because it monomorphizes (no
vtable), every call site keeps a concrete `&mut Storage` (the ~30
`guard.as_mut()` sites needed no change, and the 5 helper fns just
swapped `&mut std::fs::File` → `&mut Storage` with no deref dance),
and it matches the codebase's no-premature-abstraction style:

```rust
// common.rs
pub(crate) enum Storage {
    Disk(std::fs::File),
    Mem(std::io::Cursor<Vec<u8>>),
}

// std Read/Write/Seek impls forward by matching the variant.
// Three inherent methods cover the File-specific operations:
impl Storage {
    fn set_len(&mut self, size: u64) -> io::Result<()>;  // File::set_len
                                                          // / Vec::resize
    fn len(&self) -> io::Result<u64>;       // metadata().len() / vec.len()
    fn sync(&self) -> io::Result<()>;       // fsync / no-op
    fn read_all(&mut self) -> io::Result<Vec<u8>>;  // backs to_bytes()
}
```

`FileHandle` is now `Arc<Mutex<Option<Storage>>>`; `lock_file` returns
`MutexGuard<'_, Option<Storage>>`.  `set_len` takes `&mut self` (the
`Mem` variant resizes its `Vec`; every caller already holds
`&mut Storage`).  The two backends:
- **`Disk`** — trivial forwarding to `std::fs::File`.
- **`Mem`** — `Cursor<Vec<u8>>` for `Read/Write/Seek`; `set_len`
  truncates / zero-extends the `Vec`; `len` is `vec.len()`; `sync`
  is a no-op.

The lazy remote-range backend was once flagged as the point to
reconsider `dyn`; decided (2026-07) to stay with the enum —
`Storage::HttpRange` carries its own state (URL, client, position,
block cache) fine as a variant.  Reconsider `dyn` only if several
lazy backends accumulate.

### This is the basis for cfitsio's full driver set

cfitsio's drivers are all either **(a) a seekable random-access
store** or **(b) something materialized into a memory buffer**.  The
`Disk` variant *is* (a); the `Mem` variant *is* (b).  Coverage map
(✅ = shipped, ⬜ = sketched):

| cfitsio driver | how it rides on `Storage` | status |
|---|---|---|
| `file://` | the `Disk` variant; the `file:///path` URL SPELLING is also accepted (decoded to the plain path at open — see "`file://` URL spelling" below) | ✅ |
| `mem://` / `memkeep://` | the `Mem` (`Cursor<Vec<u8>>`) variant; aliases (same thing in rustfits — see "Python surface"); `from_bytes`/`to_bytes` are the byte I/O pair | ✅ |
| whole-file `.gz` (read) | `Mem` filled by gunzip-on-open | ✅ |
| whole-file `.gz` (write-back) | `Mem` + recompress-on-close (`GzEncoder` → `.gz` path) | ✅ |
| `.Z` / `.zip` whole-file codecs | LZW / zip codecs (different from gzip) | ⬜ |
| `stdin://` / `stdout://` / `"-"` | `Mem`: slurp the non-seekable reader at open / flush the sink at close | ⬜ |
| `http`/`https` (download) | fill the `Mem` buffer from the network at open (`ureq`); read-only; gunzips a `.gz` URL | ✅ |
| `ftp`/`ftps` (download) | same, via `suppaftp` (shares ureq's rustls); anonymous default, binary mode | ✅ |
| `root` / `gsiftp` (download) | needs a separate protocol crate (XRootD / GridFTP) | ⬜ |
| http **ranged** reads (remote roadmap #2) | `Storage::HttpRange`: block-cached lazy read-only backend, no full buffer (see "Design (flavor #2)" in the remote roadmap) | ✅ |
| `shmem://` | `Mem` backed by an OS shared-memory mapping | ⬜ |
| `root://` / `gsiftp://` | same as http — materialize-to-mem, or a lazy protocol backend | ⬜ |

**The one genuine caveat:** non-seekable sources (pipes, streaming
network) cannot be a `Storage` variant directly — FITS needs random
access (HDU offsets, `shift_file_tail`, etc.).  They are buffered
into the `Mem` variant at the boundary (slurp stdin at open, flush
stdout at close).  That is exactly what cfitsio does too, so it's the
standard pattern, not a limitation of the abstraction.

So `Storage` is the **single seam** every non-`file://` driver plugs
into — the argument for having done it once, properly, rather than
bolting each backend on ad hoc.

### `file://` URL spelling (shipped 2026-07-27)

`FITS("file:///abs/path", mode)` is an alternate SPELLING of a local
path (RFC 8089 / cfitsio's file driver prefix), not a new backend —
the URL is decoded to the plain path at the very top of `FITS::new`,
so everything downstream (mode handling incl. all three modes, `.gz`
detection + write-back, disk open, repr) sees only the decoded path.
`FITS.filename` returns the DECODED path, which is what makes the gz
write-back and error messages work unchanged.

Decode rules (`decode_file_url` in `fits.rs` — a pure function taking
`windows: bool` so unit tests cover both platforms from Linux):

- Accepted authorities: empty (`file:///path`) and `localhost`
  (case-insensitive).  Any other host → ValueError (names a remote
  machine; on Windows it would be a UNC share — out of scope).
- Percent-escapes decode STRICTLY: both digits must be hex, the
  decoded bytes must be valid UTF-8; malformed escapes raise
  (explicit-mistake-rejection policy — deliberately NOT the
  WHATWG-lenient pass-through the `percent-encoding` crate does).
  `+` is left verbatim (query encoding, not path encoding); `?`/`#`
  are left verbatim (legal Unix filename bytes; file URLs carry no
  query/fragment).
- Windows drive letters: `/C:/data` → `C:/data` (leading slash is
  URL syntax), applied only when `cfg!(windows)`.
- `remote=` + `file://` → tailored ValueError (it names a local
  file), checked BEFORE decoding so the message references the URL.

**No URL crate, deliberately.**  The `url` crate would pull in
`idna` → ICU4X unicode tables (heavy) to strip a prefix; small
crates like `file_url` are a supply-chain surface for ~60 auditable
lines; and `percent-encoding` (already in-tree via ureq) is lenient
where we want strict.  `decode_file_url` is a pure seam — swap in
the `url` crate later if URL handling ever grows real complexity
(UNC support, userinfo, query semantics).

Tests: `tests/test_fits_file_url.py` (15 cases: read/localhost/
percent-decode/UTF-8/convenience-read, w+ create + r+ mutate +
`.gz` round-trip through the URL spelling, all rejection paths,
filename-is-decoded, pathlib sanity) plus 4 Rust unit tests in
`fits.rs` (basic forms, percent decoding, rejections incl. the
`%+5` from_str_radix trap, drive-letter × windows flag matrix).

### Cheap shortcut (superseded for read-from-bytes)

Before the seam landed, the "I already have FITS bytes (DB blob,
socket, astropy) and want to parse them" case had a zero-refactor
shortcut: spill the bytes to a temp file and open that.  **No longer
needed** — `FITS.from_bytes(b)` now parses directly from a
`Cursor<Vec<u8>>`, zero-disk.  The temp-file trick remains the
fallback for the *remote* roadmap (download whole file → open),
where it's the deliberate "download-then-open" design, not a
shortcut.

### Python surface (shipped)

Two layers, chosen so cfitsio/fitsio migrators see familiar names and
everyone else gets a Pythonic path:

- **cfitsio driver names (primary surface).**  `FITS("mem://", "w+")`
  and `FITS("memkeep://", "w+")` both open an empty in-memory file.
  These are the names sophisticated users already know from
  cfitsio/fitsio, and — being `scheme://`-shaped — they slot into the
  *same* constructor prefix-dispatch branch (`is_mem_url` in
  `fits.rs`) the remote roadmap will use for `http://` / `https://`,
  rather than needing a special-cased magic filename.  (An earlier
  sketch proposed a SQLite-style `":memory:"` sentinel; dropped in
  favor of the cfitsio spelling for familiarity and dispatch
  uniformity.)
- **`to_bytes()` / `from_bytes()` (Pythonic pair).**
  `fits.to_bytes()` returns the file's current bytes as a Python
  `bytes` (works on `Mem` *and* `Disk` — for `Disk` it flushes then
  reads the whole file, loading it into RAM; call before `close()`,
  which drops the buffer).  `rustfits.FITS.from_bytes(b, mode='r')`
  parses bytes you already hold (DB blob, socket, astropy) directly
  from a `Cursor<Vec<u8>>` — no disk.  This layer exists because
  cfitsio's *native* extraction is clunky (hand it a buffer pointer +
  size); the byte methods are the discoverable, idiomatic way in and
  out.

**Shipped semantics:**
- `from_bytes` **copies** the input into a private `Vec`, so the
  returned `FITS` is fully independent of the source object; accepts
  `mode='r'` (default) or `'r+'`; rejects `'w+'` (it would discard the
  bytes you just passed — use `FITS("mem://", "w+")` to start empty).
- An empty `mem://` file opened `w+` has zero HDUs (same as a fresh
  `w+` disk file); `to_bytes()` on it returns `b""`.
- **Zero HDUs is only legal in `w+`** (2026-07).  In `'r'`/`'r+'` a
  parse that yields zero HDUs — an empty file, a sub-block stub, or
  `mem://` itself (always empty at open) — raises `OSError` at open
  instead of deferring to a confusing "HDU index out of range" on
  first access.  `from_bytes` (read modes only) likewise raises
  `ValueError` on empty/short input.  Matches fitsio and astropy,
  which both reject an empty file at open in every mode.  A zero-HDU
  parse result is equivalent to "content shorter than one 2880-byte
  block": anything one block or longer either parses or raises inside
  `parse_hdus_from_file`, so `empty_open_error` (fits.rs) can report
  the byte count precisely.
- **Read-only mode is advisory for mem files.**  A `Cursor<Vec<u8>>`
  has no OS permission layer, so (unlike a `Disk` file opened `"r"`)
  writes to a `mem://`/`from_bytes` file aren't rejected by the OS.
  Harmless — writes only touch the private in-memory copy — but worth
  knowing.  A cross-cutting Rust-level writable gate was deemed out of
  scope (disk relies entirely on OS enforcement today).

**`mem://` and `memkeep://` are aliases — both do the same thing.**  In
C the distinction is load-bearing (the caller manages the buffer
pointer; `memkeep://` means "don't free it on close so I can read it
back").  In rustfits the buffer is a `Vec` owned by the `FITS`
pyclass, alive exactly as long as the Python object, and `to_bytes()`
copies it out regardless of which name opened the file — so the
keep/free semantic doesn't map onto anything the Python user controls.
Both names back the same `Cursor<Vec<u8>>` impl; `to_bytes()` is the
supported extraction path either way.  We accept both purely so a
migrator's existing spelling keeps working.

### Main tradeoff

The whole file lives in RAM for a `mem://` file — which negates
rustfits's "~1 MiB above the output array" RSS property, but that's
inherent to mem files, not a flaw.  (The `Disk` path is unchanged and
keeps the streaming property.)  The enum change touched the
locked-handle type, so the whole `src/` tree recompiled once even
though most sites didn't change semantically — a one-time cost.

**Where the remaining work lives:** the unshipped rows in the coverage
map above (gz / stdin / shmem) are each a new `enum Storage` variant
filled at the open boundary.  The remote `http`/`https` *download*
case is the same (fill `Mem` from the network); the remote **ranged**
case (remote roadmap #2) shipped as its own lazy read-only variant,
`Storage::HttpRange` in `src/remote_range.rs` (no `dyn` switch
needed) — see "Design (flavor #2)" in the remote roadmap.

## cfitsio extended filename syntax (EFS) — deferred

cfitsio parses a rich mini-language embedded in the filename string
(`fits_open_file` does it in C, so fitsio gets it for free).  rustfits
has **only** implemented the *driver-prefix* subset of EFS — `file://`,
`mem://`, `http(s)://`, `ftp(s)://`, and the `.gz` suffix (see the
storage-driver and remote roadmaps above).  **Everything else is deferred until a user
asks**, and when it lands it should go in the planned
`rustfits.compat.fitsio` shim (translating the string into core API
calls), NOT in the core `FITS()` constructor — the core deliberately
favors explicit Python (`fits["EVENTS"]`, `hdu[a:b:c]`, `columns=`,
`rows=`) over an embedded string DSL (same reason `compress=Gzip1(...)`
won over cfitsio's `[compress R]` flat-string form).

The deferred surface, by cost (key realization: most of it rustfits
already exposes more cleanly — the genuinely-missing capability is the
Tier 3 row-filter calculator):

- **Tier 1 — trivial, high-value (small parser).**  HDU selection
  `file.fits[3]` / `[EVENTS]` / `[EVENTS,2]` (extname+extver) — by far
  the most-used part; maps to `fits[i]` / pick-by-extname.  `!file.fits`
  clobber prefix on write → `w+`.
- **Tier 2 — moderate (reuse existing machinery).**  Image subsections
  with strides `file.fits[1:512:2, *]` → `__getitem__` slicing; column
  selection `[col TIME,X,Y]` → `read(columns=...)`.
- **Tier 3 — large, each its own subproject.**  Row-filter expressions
  `[EVENTS][TIME>5000 && X<100]` — cfitsio's *calculator*: a full
  lexer/parser/evaluator with arithmetic, booleans, functions (trig,
  regexp, `gtifilter()`, `regfilter()`), column refs.  Plus
  binning/histogramming `[bin X,Y]`, GTI filtering, spatial-region
  filtering, and `[compress R 100,100]` write specifiers.

**Decision:** defer all of it; the value is migration smoothness for
existing fitsio scripts, not new capability.  Before building Tier 3,
scope how many real migrant scripts use the calculator/binning vs. just
`[EXTNAME]` — Tier 1 is a weekend in the shim; Tier 3 is a parser
project worth its own design pass.

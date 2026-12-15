# Remote file reads — download-then-open + ranged reads

*Extracted from `CLAUDE.md` to keep the always-loaded file lean.
Read this when working on URL opens, `rustfits.Remote`, or `src/remote_range.rs`.  `CLAUDE.md` carries the short summary + a pointer here.
Section cross-references ("above" / "below" / "see the X section")
may point at a sibling file in `docs/internal/` — the doc map in
`CLAUDE.md` says where each section lives.*

## Remote file reads (download-then-open) — roadmap

cfitsio can open files over the network (HTTP/FTP/root drivers).
This is the rustfits plan for the equivalent.  **Status: flavor #1
download-then-open shipped for `http`/`https` (2026-05-28) and
`ftp`/`ftps` (2026-05-28); flavor #2 (ranged reads) fully shipped
2026-07-24 — Phases 1 + 2 (`remote="ranged"` / `Remote(...)` incl.
the download-mode `headers=`/`timeout=` retrofit) and Phase 3
(docs); `root`/`gsiftp` deferred (need separate protocol
crates).**

Two distinct flavors, very different cost:

1. **Download-then-open (shipped: http/https/ftp/ftps).**  Fetch the
   whole remote file into a `Storage::Mem` buffer, then parse it like
   any in-memory file.  Read-only against the remote (no write-back);
   pays the full download even for a one-tile read.  This is
   essentially what cfitsio does for most of its network drivers.
   See "Design (flavor #1, as built)" below.
2. **Ranged partial reads (shipped — see "Design (flavor #2)"
   below).**  HTTP `Range` requests so `fits["sci"][100:200]` or a
   single compressed tile pulls only the bytes it needs — the real
   payoff for a multi-GB `.fz` on a server.  The storage seam this
   needs is **already done**: `common.rs`'s `FileHandle` is now
   `Arc<Mutex<Option<Storage>>>` (see the "In-memory files +
   storage-driver abstraction" roadmap below).  Decision (2026-07):
   a new `Storage::HttpRange` enum variant, NOT the
   `Box<dyn FitsStorage>` switch earlier notes mused about — a
   variant carries its own state (URL, http client, position,
   block cache) just fine and keeps monomorphization.  Read-only
   (the in-place grow / `shift_file_tail` / taint machinery is
   fundamentally local); requires the server to honor Range
   (hard error otherwise, no silent fallback).

### Design (flavor #1, as built)

Implemented by downloading the whole file into a `Storage::Mem`
buffer and parsing it like any in-memory file — simpler than the
original temp-file sketch, and it reuses the `Mem` backend the
storage seam already provides (no `TempPath` guard, no new `FITS`
field, no cleanup).

**Where it lands.**  One branch at the top of `FITS::new`
(`src/fits.rs`), checked before the local-`.gz` and disk branches:

```rust
} else if is_remote_url(&filename) {       // http:// or https://
    if mode != "r" { /* reject: remote is read-only */ }
    let mut bytes = download_remote(py, &filename)?;   // GIL released
    if url_path_is_gz(&filename) { /* gunzip bytes */ }
    Storage::Mem(Cursor::new(bytes))
}
```

`FITS.filename` keeps the URL (for repr).  `to_bytes()` returns the
downloaded (and, for a `.gz` URL, decompressed) bytes.

**Decisions (as built).**
- *HTTP crate: `ureq` 3.x* (blocking-native, rustls TLS, no tokio) —
  the right fit for the synchronous PyO3 path.  `download_remote`
  does `ureq::get(url).call()?.into_body().into_reader()` →
  `read_to_end`.  **Kept default-on, NOT behind a Cargo feature.**
  Footprint is moderate: ~30 transitive crates (≈29 net new;
  `flate2` was already ours) on `ring` + `rustls` — the leanest real
  HTTPS stack (`reqwest` would add tokio + hyper + far more).
  One-time `ring` `cc` build; minor `.so` size.  Not worth the
  cfg-gating complexity; revisit only if the build weight becomes a
  real complaint.
- *Whole file in RAM*, not streamed to a temp file.  The original
  sketch favored a temp file for bounded memory; the `Mem` backend
  makes the in-RAM path trivial and consistent with `mem://` /
  `.gz`.  For huge remote files the real answer is flavor #2 (range
  reads), which avoids downloading the whole thing at all — so
  bounded-memory *whole-file* download isn't worth the temp-file
  complexity.  (A streamed-to-temp-file variant stays a possible
  follow-up if a workload needs it.)
- *GIL released during the fetch* via `py.detach(...)` (pyo3 0.28's
  rename of `allow_threads`).
- *Read-only, enforced early.*  `r+`/`w+` raise before any network
  request.  `rustfits.read` / `read_header` get remote support for
  free (they open via `FITS`).
- *FTP crate: `suppaftp` 6.x* (`rustls` feature → **shares** ureq's
  rustls 0.23, no second TLS stack).  `download_ftp` parses
  `ftp://[user[:pass]@]host[:port]/path` (anonymous default, port 21),
  forces `FileType::Binary` (FTP defaults to ASCII, which would mangle
  FITS), and `RETR`s into a Vec.  `ftps` = explicit `AUTH TLS` via
  `RustlsFtpStream::into_secure` with a connector built from
  `webpki-roots` (`ftps_connector`); we declare `rustls` +
  `webpki-roots` as direct deps (already in-tree, `default-features =
  false` + `ring` to avoid the aws-lc-rs default).  Plain vs FTPS are
  distinct suppaftp types, so `download_ftp` has two arms.  `root` /
  `gsiftp` still deferred (separate protocol crates).
- *`.gz` composes:* a URL whose path (sans `?query` / `#frag`) ends
  in `.gz` is gunzipped after download (`maybe_gunzip_url`, shared by
  the http and ftp branches), same as a local `.gz` path.
- *No caching.*  Each `FITS(url)` downloads fresh.  An on-disk cache
  keyed by URL + ETag/Last-Modified is a possible follow-up; deferred
  (invalidation complexity) unless repeat-open is a real pattern.

Tests: `tests/test_fits_remote.py` (11 cases, local `http.server`) and
`tests/test_fits_ftp.py` (10 cases, local `aioftp` server in a
background asyncio thread — a test-only dep in
`conda-test-requirements.txt`; we use `aioftp` not `pyftpdlib` because
the latter still imports the `asynchat` module removed in Python 3.12).
Both are deterministic, no external network.  A full `https` / `ftps` handshake
isn't unit-tested locally (would need a CA-valid server); `https` is
all inside `ureq`, and the `ftps` path is exercised by a negative test
(`ftps://` to the plain server → the `AUTH TLS` upgrade fails, proving
the connector build + `into_secure` run).

### Design (flavor #2, ranged reads — shipped 2026-07-24)

Designed and shipped 2026-07-24 (all three phases below).
`FITS(url, "r", remote="ranged")`
opens a remote file WITHOUT downloading it; header reads, image
slices, table column reads, and compressed-tile reads fetch only
the byte ranges they touch via HTTP `Range` requests.  The payoff
case is slicing a multi-GB `.fz` sitting on an archive server.

**Rust-native, not fsspec.**  We considered wrapping a Python
fsspec file object inside `Storage` (the model astropy's
`use_fsspec=True` rides on); rejected:

- *GIL / lock-order inversion.*  `Storage` ops run under the
  per-file mutex and today never need the GIL (some callers run
  under `py.detach`).  A Python-backed storage would have to
  re-acquire the GIL while holding the file mutex — the classic
  two-lock deadlock, made real by fsspec's asyncio machinery
  running arbitrary Python on callbacks.
- *It inverts the value proposition.*  The I/O path being pure
  Rust from numpy buffer to syscall is the product; per-read
  Python calls reintroduce the per-call overhead the meta-cache
  phases removed.
- *Dependency philosophy.*  rustfits runs on numpy alone, and the
  Rust side needs ~nothing new: `ureq` (already shipped for
  download mode), `BytesBoundLruCache` (`cache.rs`), rustls.

Plain HTTPS covers most real archives (MAST / IRSA / ESA; public
S3/GCS objects and presigned URLs are plain HTTPS).  The escape
hatch for exotic backends is fsspec-downloads-then-
`FITS.from_bytes`, not fsspec-inside-Storage.

**API.**  A `Remote` config object — parallel to the
`compress=Gzip1(...)` pattern, and like those a Rust pyclass
(new sibling of `src/zimage/compression_config.rs`) re-exported
in `rustfits/__init__.py` — keeps transport knobs out of the
`FITS()` signature:

```python
rustfits.Remote(
    ranged=False,          # False = download-then-open
    headers=None,          # dict[str, str]; BOTH modes; http(s) only
    timeout=None,          # seconds; BOTH modes; http(s) only
    block_bytes=1 << 20,   # ranged only: fetch granularity
    cache_bytes=32 << 20,  # ranged only: block-LRU budget
)

f = rustfits.FITS(url, "r", remote="ranged")        # shorthand
f = rustfits.FITS(
    url, "r",
    remote=rustfits.Remote(ranged=True,
                           headers={"Authorization": tok}))
```

- **One class, not two.**  `compress=` uses per-algorithm classes
  because their parameters are disjoint; here the two modes SHARE
  `headers`/`timeout` and only `block_bytes`/`cache_bytes` are
  ranged-only, so a single class with a `ranged` flag wins.
  `headers=`/`timeout=` retrofit onto the shipped download mode
  (token-gated archives need auth for full downloads too) — the
  object is not range-specific.
- **Accepted forms for `remote=`:** `None` (default: download for
  URLs, exactly today's behavior), the string `"ranged"`
  (≡ `Remote(ranged=True)`), or a `Remote` instance.
  `remote=True` is rejected — "remote: yes" is already implied by
  the URL, so a bare True has no meaning.  No `"download"` string
  either: that's just the default, and
  `Remote(ranged=False, headers=...)` is the download-with-knobs
  spelling.
- **Validation (all before any network I/O):**
  - `block_bytes=` / `cache_bytes=` with `ranged=False` →
    ValueError (explicit-mistake rejection, same policy as the
    dict-source protected-key rule).
  - `remote=` with a non-URL path → ValueError.
  - `remote=` with `mode != "r"` → ValueError (remote is
    read-only in both modes already).
  - `ranged=True` + `ftp://`/`ftps://` → ValueError (http/https
    only; FTP REST-based ranges are out of scope).
  - `ranged=True` + `.gz` URL → ValueError (gzip isn't seekable;
    download mode handles those).
  - `headers=` / `timeout=` + ftp URL → ValueError (HTTP-only
    knobs in the MVP; extend to suppaftp later if asked).
- **Hard error, no silent fallback**, when the server ignores
  `Range` (probe returns 200): a user who constructed
  `Remote(ranged=True)` stated intent, and silently downloading a
  40 GB file they specifically asked NOT to download wholesale is
  the worse surprise.  The error message suggests `ranged=False`.
  A `fallback=` knob can be added later if this annoys anyone.
- **Convenience boundary intact:** `rustfits.read` /
  `read_header` do NOT grow `remote=` (they keep working on URLs
  via default download).  Range/auth users write the two-line
  explicit `FITS(...)` form — same rule that kept `compress=` out
  of `convenience.py`.
- `to_bytes()` on a ranged file raises (it would download the
  whole file; the message points at download mode).

**Storage backend.**  A third variant —
`Storage::HttpRange(HttpRangeStore)`, struct in a new
`src/remote_range.rs`, variant wired in `common.rs`:

```rust
pub(crate) struct HttpRangeStore {
    url: String,
    agent: ureq::Agent,     // keep-alive: one TLS handshake,
                            // then per-request RTT
    headers: Vec<(String, String)>,
    len: u64,               // from the open-time probe
    pos: u64,               // Seek is arithmetic, no network
    block_bytes: u64,
    cache: BytesBoundLruCache<u64>,  // block idx -> Arc<Vec<u8>>
    bytes_fetched: u64,     // stats (tests / future accessor)
    requests: u64,
}
```

- `read(buf)`: clamp the span to `len` (File-like EOF: short
  read / 0 at EOF).  Find the blocks the span touches, collect
  the misses, group them into contiguous runs, fetch each run
  with ONE `Range: bytes=a-b` request (the response body is split
  into block-sized cache entries; the file's last block is
  short).  Copy from the cached `Arc<Vec<u8>>`s into `buf`.
  This block cache is the load-bearing piece: the codebase does
  many tiny reads (2880-byte header blocks, 8/16-byte heap
  descriptors), and per-read requests would cost one WAN round
  trip each.  Block caching + run coalescing makes tiny reads
  cache hits and big strip reads single requests.
- `seek`: pure position arithmetic (`SeekFrom::End` uses `len`).
- `write` / `set_len`: `Err` (unreachable — mode-gated — but
  defensive).  `sync`: no-op.  Never dirty, never taints
  (read-only: nothing can diverge).
- Extract two pure functions so the block machinery gets Rust
  unit tests with no network (rice.rs-style `#[cfg(test)]`):
  `plan_block_fetches(span, block_bytes, have) -> Vec<Run>` and
  `parse_content_range(&str) -> Option<u64>`.

**Probe at open** (in the `FITS::new` remote branch, after mode
validation): `GET` with `Range: bytes=0-0` + user headers.

- `206` + `Content-Range: bytes 0-0/TOTAL` → ranged mode with
  `len = TOTAL`.  Unknown total (`*/...`) → error.
- `200` → server ignores Range → the hard error above.
- Anything else → error naming the status code.

GET-with-tiny-range rather than HEAD: some servers mishandle
HEAD, and the probe doubles as a reachability + auth check
(fsspec uses the same trick).

**Semantics + caveats (document in the tutorial):**

- Whole-file reads through ranged mode are WORSE than download
  mode: N serialized block requests, each paying an RTT.
  Guidance: touching a small fraction → `"ranged"`; reading most
  of the file → default download.  Adaptive readahead (grow the
  fetch span on sequential access, fsspec-style) is the follow-up
  if a real workload needs both patterns in one session.
- Eager open costs ~1 block fetch per HDU header — fine for
  typical files.  The shelved lazy-open design (Performance TODO
  #2, Option C) composes naturally if many-HDU remote files show
  up.
- Fetches run under whatever GIL state the calling read path has;
  where the GIL is held, other Python threads wait out the RTT.
  Two consequences, discovered while building the test suite:
  - An HTTP server running as a THREAD in the same process cannot
    serve ranged fetches: the fetch blocks holding the GIL, and
    the server thread needs the GIL to answer → deadlock.  (The
    open-time probe runs under `py.detach`, so probe-only
    interactions are safe.)  This is why the test server runs in
    a SUBPROCESS.  Real remote servers are unaffected.
  - Do NOT "fix" that by detaching around fetches
    (attach-then-detach inside `fetch_blocks`): releasing the GIL
    while holding the file mutex creates the mutex/GIL lock-order
    inversion — another thread holding the GIL and blocked on the
    file mutex would deadlock against the fetch thread trying to
    re-acquire the GIL.  Holding the GIL through the fetch is the
    deadlock-free choice for multithreaded callers; the cost is
    just latency for other threads.
- Network errors surface as `OSError` (the io::Error mapping).
  No retries in the MVP.
- The compressed-HDU tile cache sits ABOVE this block cache; both
  are bounded (32 MB defaults each).

**Testing** (`tests/test_fits_remote_ranged.py`, 26 cases; all
local and deterministic):

- Python's stock `http.server` handler ignores `Range` (returns
  200 full-body) — convenient: a subclass that honors single
  ranges and counts requests + bytes served powers the positive
  tests, while the STOCK handler exercises the hard-error path.
  The Range server runs in a SUBPROCESS (see the GIL caveat
  above; an in-process thread server deadlocks against GIL-held
  fetches), with `/__stats__` + `/__reset__` control endpoints
  the test process queries via urllib.  Stats are updated BEFORE
  the response body is sent, so a stats query issued after a
  client read completes can never race the last update.  The
  in-process PLAIN server is fine for the hard-error test —
  only the detached probe ever talks to it.
- Correctness: full read / image slice / table column /
  multi-HDU walk / compressed-tile slice, each vs a local read
  of the same fixture.
- PARTIALITY (the point of the feature): server-side
  bytes-served assertions — header-only read ≪ file size;
  compressed slice ≈ touched tiles + headers, ≪ heap size.
- Block machinery: tiny `block_bytes` (e.g. 4096) forcing
  multi-block spans + run coalescing; tiny `cache_bytes` (thrash
  but stay correct); reads spanning block boundaries; EOF
  semantics.
- Headers: handler asserts `Authorization` arrives — in ranged
  AND download modes.
- Every rejection path in the validation matrix above, plus
  `remote=True`, `to_bytes()`, and the stock-handler 200 hard
  error (message mentions `ranged=False`).
- Shorthand equivalence: `remote="ranged"` behaves identically
  to `remote=Remote(ranged=True)`.
- Rust unit tests on the two extracted pure functions.

**Phasing** (independently landable):

1. ✅ **Core** (2026-07-24) — `Remote` pyclass + `remote=` kwarg
   parsing + validation matrix; `HttpRangeStore` +
   `Storage::HttpRange`; probe; block cache; headers/timeout
   applied in ranged mode; the test file.  http/https only.
2. ✅ **Retrofit knobs onto download mode** (2026-07-24, folded
   into the Phase 1 change — it was ~10 lines once `build_agent`
   existed, and silently IGNORING `Remote(headers=...)` in
   download mode would have been an auth hazard) —
   `download_remote` takes `Option<&Remote>` and threads
   headers/timeout through the shared `build_agent`.  FTP stays
   knob-free (validation rejects).
3. ✅ **Docs** (2026-07-24) — `docs/tutorial/drivers.rst` gains the
   `ranged-reads` section (payoff example, how-it-works, the
   `Remote` object, ranged-vs-download decision + block/cache
   tuning rules of thumb, caveats incl. the hard-error rule);
   `limitations.rst` gains the ranged-remote entry and the updated
   GIL bullet (block fetches hold the GIL deliberately — the
   lock-order rationale); `docs/api/fits.rst` autodocs
   `rustfits.Remote`.  The optional perf sanity script
   (`perf/perf-remote-ranged.py`) was NOT built — against a
   localhost server the RTT is ~0 so the ranged-vs-download
   comparison would be uninformative; revisit only if someone
   wants real-network numbers.

**Deferred follow-ups (don't build without a real ask):**
adaptive readahead; retries/backoff; persistent on-disk block
cache (fsspec `filecache::` analog); a public `bytes_fetched`
accessor; native S3/GCS auth (presigned URLs already work);
multipart ranges; lazy-open composition.

"""The master copy of rAidiology's data on Backblaze B2 (owner, 2026-10-26: "pretty much everything to do with this is
backed up there, as it is both large and it was a little bit of a hassle to get ahold of"; G: is to be unplugged).

A set (one folder) goes up as ~1 GB tar shards cut only between folders, so a case stays in one shard unless its folder
alone passes twice the size. Beside each shard is its index (every file's path, byte offset, size and sha256), and when
the last shard is in, the set's merged index.jsonl.gz and its manifest.json. So a set can be pulled whole (big shards
fill the line), pulled in part (only the shards a glob needs), or read one file at a time by byte range, never
downloading the rest. Millions of loose files would have uploaded and listed slowly; one archive per set would have
had to come down whole.

  <prefix>/<set>/shard-00000.tar          the files, as a plain tar (scan files are compressed already)
  <prefix>/<set>/shard-00000.idx.json.gz  that shard's files: p path, o data offset, n size, h sha256
  <prefix>/<set>/index.jsonl.gz           every file, with s its shard
  <prefix>/<set>/manifest.json            written last: its presence means the set is complete

Each shard is checked after upload (size and the sha256 we computed, kept in the object's metadata) before its staged
copy is deleted. A run cut short goes on where it stopped: a shard already in the bucket with the same files is not
packed again, and a set with a manifest is skipped. Reading the slow disks (TURN_DRIVES) takes a core.fetch.Turn,
handed on between shards. The bucket's key (RAID_B2_* in the workspace .env, written by a one-time value-blind mint)
can list, read and write but not delete, so this tool can never destroy what is up there.

Usage:
  python tools/cloud_store.py push     <folder> [--name SET] [--prefix datasets] [--shard-gb 1] [--uploads 2]
  python tools/cloud_store.py push-all <parent> [--prefix datasets] [--skip a,b] [--only a,b]
  python tools/cloud_store.py pull     <set> --to <folder> [--prefix datasets] [--match GLOB]
  python tools/cloud_store.py presign  <set> --out plan.json [--match GLOB]... [--exclude-from FILE] [--hours 6]
                                       (download links for the shards the globs need, for a box without the key)
  python tools/cloud_store.py pull-urls plan.json --to <folder> [--jobs 8]   (on that box: fetch, check, resume)
  python tools/cloud_store.py mirror-plan <url> --name SET --md5 HEX --out plan.json [--hours 12]
  python tools/cloud_store.py relay    plan.json --out relay.json [--jobs 16]   (on an AWS box, no key)
  python tools/cloud_store.py mirror-finish plan.json relay.json
                                       (a published zip copied into the bucket unchanged, publisher -> AWS -> bucket,
                                        never through this PC; its members are then read by range: mirror_plan())
  python tools/cloud_store.py cat      <set> <path> [--out FILE] [--prefix datasets]
  python tools/cloud_store.py ls       [--prefix datasets]
  python tools/cloud_store.py verify   <set> [--prefix datasets] [--sample 50]   (random files vs index and source)
  python tools/cloud_store.py selftest              (packs a made-up folder and reads every file back by offset)
  python tools/cloud_store.py usage [--since DAY]   (the whole account: storage per bucket, $/month, credit used)
  python tools/cloud_store.py progress              (a bar: GB in the bucket of GB to send, time left per lane; then
                                                     a second: GB of G:'s sets repacked on G: as 1 GB bundles)
  python tools/cloud_store.py fetch    <set> --to <folder> [--prefix datasets]   (the set's bundles, as they are)
  python tools/cloud_store.py localize <parent> --to <folder> [--links DIR] [--remove] [--drop-first]
                                       (each set under parent becomes bundles in folder; --remove deletes the loose copy;
                                        --drop-first deletes every covered loose set first, then fetches them all)
  pull, cat, verify and ls take --local <folder> to read bundles fetched there instead of the bucket
"""
import argparse
import contextlib
import fnmatch
import datetime
import gzip
import hashlib
import io
import json
import os
import queue
import stat
import struct
import sys
import tarfile
import tempfile
import threading
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor

ROOT =os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from core import paths
from core.fetch import Turn

STAGE = os.environ.get("RAIDIOLOGY_CLOUD_STAGE", "E:/rAidiology/tmp/cloud-stage")
MAX_UNREADABLE = 20            # more bad files than this in one set means the disk itself is in trouble: stop the set
BLOCK = 512
READ = 8 << 20                 # bytes per read from a source disk
SMALL = 4 << 20                # files this size or less are read whole, several at once
# small files read at once: G: 36 files/s one at a time, 116 at 8 (2026-10-26); 32 was no faster than 8 on
# omama-db-2d-1024 (2026-10-27: 36.4 vs 36.7 reads/s, 16.6 vs 15.8 MB/s, disk 100% busy). RAIDIOLOGY_CLOUD_PREFETCH sets it
PREFETCH = int(os.environ.get("RAIDIOLOGY_CLOUD_PREFETCH", "8"))
AHEAD = max(64, 2 * PREFETCH)  # how far in front of the writer they are read (at most AHEAD x SMALL held)
# a shard is sent this many times before its set fails. B2 pins a multipart upload to one storage vault, and
# botocore's own 10 tries all go to it: on 2026-10-27 omama-db-2d-1024 lost shard 46 to ConnectionClosedError
# on part 5 of one upload while the other shards went up beside it. A fresh upload can land on another vault
SEND_TRIES = 3
PULL_TRIES = 6                 # read retries for transient B2 HTTP 503 blips on shard pulls
SEND_WAIT = 60                 # seconds before the second try, doubled before each one after
# localize keeps a loose folder holding a file written later than this before its set's first shard went up: the
# file may have changed after it was read (a cold set's files are days old; a false keep costs nothing)
CHANGED_SLACK = 3600
# fetch rests the bundles disk when a shard goes onto it slower than SLOW_WRITE (copy plus flush; shards under
# PACE_MIN are too small to judge). G: (an ST8000DM004, drive-managed SMR, over USB), measured 2026-10-27: after about
# 40 GB of steady writing each 1 MB write took ~5 s (0.5 MB/s) and the USB link reset; 10 idle minutes did not bring
# it back, 47 did (19 MB/s at 0.03 s a write). Writing on at 0.5 MB/s never lets its cache drain, so a slow shard
# earns a rest of REST[0] seconds, doubled while shards stay slow, at most REST[1]; the next shard keeps downloading.
# A set's last slow shard does not rest inside fetch: the rest is owed and taken before the next set's lock and
# first write (rest_owed), so a finished set is not held open, nor its lock kept, for an hour.
SLOW_WRITE = 5e6
PACE_MIN = 256 << 20
REST = (1800, 3600)
_slow = [0]                    # slow shards in a row, across sets
_owed = [0]                    # seconds of rest the bundles disk is owed before its next write
# shards fetch downloads ahead of the one it is writing, each on 16 connections. Measured 2026-10-27 (2.2 GB shards):
# one alone 89 MB/s, 4 at once 103 MB/s, 7 at once lost a connection (SSLEOFError past botocore's own retries). A
# download that fails is started again, FETCH_TRIES in all, before its set stops
FETCH_AHEAD = max(1, int(os.environ.get("RAIDIOLOGY_CLOUD_FETCH_AHEAD", "2")))
FETCH_TRIES = 3


def rest_owed():
    """Take the rest a set's last slow shard left owed (see SLOW_WRITE)."""
    if _owed[0]:
        print(f"resting the bundles disk {_owed[0] // 60} min before the next set, so its write cache can drain",
              flush=True)
        time.sleep(_owed[0])
        _owed[0] = 0


def env():
    """RAID_B2_* from the workspace .env (beside the repo, never in it)."""
    vals = {}
    with open(os.path.join(paths.BESIDE, ".env"), encoding="utf-8") as f:
        for line in f:
            k, _, v = line.strip().partition("=")
            if k.startswith("RAID_B2_"):
                vals[k] = v
    return vals


def client():
    import boto3
    from botocore.config import Config
    e = env()
    region = e["RAID_B2_S3"].split("//")[1].split(".")[1]          # https://s3.us-east-005.backblazeb2.com
    s3 = boto3.client("s3", endpoint_url=e["RAID_B2_S3"], region_name=region,
                      aws_access_key_id=e["RAID_B2_KEY_ID"], aws_secret_access_key=e["RAID_B2_APP_KEY"],
                      config=Config(signature_version="s3v4", retries={"max_attempts": 10, "mode": "adaptive"},
                                    request_checksum_calculation="when_required",
                                    response_checksum_validation="when_required"))
    return s3, e["RAID_B2_BUCKET"]


class Missing(Exception):
    """What a missing key raises from a DirStore: the bucket client's 404, so head() reads it as absent."""

    def __init__(self, key):
        super().__init__(key)
        self.response = {"Error": {"Code": "404"}}


class DirStore:
    """A folder laid out like the bucket (<prefix>/<set>/shard-00000.tar ...), as fetch and localize leave it on a
    cold disk, read through the same calls pull, cat, verify and ls make of the bucket."""
    exceptions = type("E", (), {"ClientError": Missing})

    def __init__(self, root):
        self.root = root

    def _path(self, key):
        return os.path.join(self.root, *key.split("/"))

    def head_object(self, Bucket, Key):
        p = self._path(Key)
        if not os.path.isfile(p):
            raise Missing(Key)
        return {"ContentLength": os.path.getsize(p), "Metadata": {}}

    def get_object(self, Bucket, Key, Range=None):
        if not os.path.isfile(self._path(Key)):
            raise Missing(Key)
        if not Range:
            return {"Body": open(self._path(Key), "rb")}
        a, b = (int(x) for x in Range.removeprefix("bytes=").split("-"))
        with open(self._path(Key), "rb") as f:
            f.seek(a)
            return {"Body": io.BytesIO(f.read(b - a + 1))}

    def get_paginator(self, op):
        root = self.root

        class Pages:
            def paginate(self, Bucket, Prefix, Delimiter="/"):
                d = os.path.join(root, *Prefix.strip("/").split("/"))
                names = sorted(x for x in os.listdir(d) if os.path.isdir(os.path.join(d, x))) if os.path.isdir(d) else []
                return [{"CommonPrefixes": [{"Prefix": f"{Prefix}{x}/"} for x in names]}]
        assert op == "list_objects_v2", op
        return Pages()


def store(local):
    """The bucket, or with `local` a folder of bundles fetched from it (a cold disk), read the same way."""
    return (DirStore(local), None) if local else client()


def transfer(uploads):
    """4 parts in flight per shard, so --uploads N keeps 4N connections busy. One B2 connection carried about 4.5 MB/s
    here (2026-10-26), so a lane's speed is set by its connection count: raise --uploads, not the part size."""
    from boto3.s3.transfer import TransferConfig
    return TransferConfig(multipart_threshold=64 << 20, multipart_chunksize=64 << 20, max_concurrency=4)


def head(s3, bucket, key):
    try:
        return s3.head_object(Bucket=bucket, Key=key)
    except s3.exceptions.ClientError as ex:
        if ex.response.get("Error", {}).get("Code") in ("404", "NoSuchKey", "NotFound"):
            return None
        raise


def get_json(s3, bucket, key):
    body = s3.get_object(Bucket=bucket, Key=key)["Body"].read()
    return json.loads(gzip.decompress(body) if key.endswith(".gz") else body)


def walk(top, times=False):
    """Every file under top as (relative posix path, size), sorted; with `times`, (path, size, mtime), the time
    coming free with the listing. junction-safe: a junction or link (a reparse point) is neither followed nor
    listed, so a set never pulls in what a link points at."""
    out, stack = [], [top]
    while stack:
        d = stack.pop()
        with os.scandir(d) as it:
            for e in it:
                st = e.stat(follow_symlinks=False)
                if stat.S_ISLNK(st.st_mode) or getattr(st, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                    continue
                if stat.S_ISDIR(st.st_mode):
                    stack.append(e.path)
                else:
                    rel = os.path.relpath(e.path, top).replace(os.sep, "/")
                    out.append((rel, st.st_size, st.st_mtime) if times else (rel, st.st_size))
    out.sort()
    return out


def plan(files, target):
    """Shards of about `target` bytes, cut where the folder changes (or at twice the target inside one folder)."""
    shards, cur, size, last = [], [], 0, None
    for rel, n in files:
        folder = rel.rpartition("/")[0]
        if cur and ((size >= target and folder != last) or size >= 2 * target):
            shards.append(cur)
            cur, size = [], 0
        cur.append((rel, n))
        size, last = size + n, folder
    if cur:
        shards.append(cur)
    return shards


def stamp(files):
    """What a shard holds, short enough for object metadata: its file count, bytes and a hash of its path list."""
    h = hashlib.sha256("\n".join(r for r, _ in files).encode()).hexdigest()[:16]
    return {"files": str(len(files)), "srcbytes": str(sum(n for _, n in files)), "paths": h}


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(READ):
            h.update(b)
    return h.hexdigest()


def mtime_of(path):
    try:
        return os.path.getmtime(path)
    except OSError:
        return float("inf")


def changed(src, listing, rows, since):
    """The files of `listing` (walk with times) that the bucket's index `rows` ({path: row}) does not hold as they are:
    new, another size, or other content. Content is read only for a file written after `since` (None: every file), so a
    repeat push does not read a whole cold set again. One that cannot be read counts as changed: pack judges it."""
    out = []
    for rel, n, mtime in listing:
        r = rows.get(rel)
        same = r is not None and r["n"] == n
        if same and "h" in r and (since is None or mtime > since):
            try:
                same = digest(os.path.join(src, rel)) == r["h"]
            except OSError:
                same = False
        if not same:
            out.append(rel)
    return out


def readable(path):
    try:
        digest(path)
    except OSError:
        return False
    return True


class Hashing(io.RawIOBase):
    """A write-only file that hashes what passes through it and knows its position (tarfile asks tell())."""

    def __init__(self, f):
        self.f, self.h, self.at = f, hashlib.sha256(), 0

    def writable(self):
        return True

    def write(self, b):
        self.f.write(b)
        self.h.update(b)
        self.at += len(b)
        return len(b)

    def tell(self):
        return self.at


class Reading:
    """A source file read once into the tar, hashed on the way."""

    def __init__(self, f):
        self.f, self.h = f, hashlib.sha256()

    def read(self, n=-1):
        b = self.f.read(n)
        self.h.update(b)
        return b


class Unreadable(Exception):
    """A source file the disk would not give back (a bad sector, a drive dropping off)."""

    def __init__(self, rel, err):
        super().__init__(f"{rel}: {err}")
        self.rel = rel


def slurp(p):
    with open(p, "rb") as f:
        return f.read()


def pack(src, files, out):
    """Write one shard to `out`; return (its sha256, its index rows). A file that cannot be read raises
    Unreadable, and the caller packs the shard again without it. Small files are read PREFETCH at a time, up to
    AHEAD files in front of the writer, so a hard disk can order its own seeks; big ones stream READ at a time."""
    rows = []
    ahead, nxt = {}, 0
    with ThreadPoolExecutor(PREFETCH) as pool, open(out, "wb") as raw:
        w = Hashing(raw)
        # 8 MB reads, not tarfile's 16 KB: on the USB disk G: (2026-10-26, same load) 16 KB reads ran 16 MB/s, 8 MB 41 MB/s
        with tarfile.open(fileobj=w, mode="w", format=tarfile.PAX_FORMAT, copybufsize=READ) as tf:
            for i, (rel, n) in enumerate(files):
                while nxt < min(i + AHEAD, len(files)):
                    if files[nxt][1] <= SMALL:
                        ahead[nxt] = pool.submit(slurp, os.path.join(src, files[nxt][0]))
                    nxt += 1
                p = os.path.join(src, rel)
                try:
                    st = os.stat(p)
                    if st.st_size != n:
                        raise RuntimeError(f"{rel} changed size while packing ({n} -> {st.st_size})")
                    ti = tarfile.TarInfo(rel)
                    ti.size, ti.mtime, ti.mode = n, int(st.st_mtime), 0o644
                    if i in ahead:
                        r = Reading(io.BytesIO(ahead.pop(i).result()))
                        tf.addfile(ti, r)
                    else:
                        with open(p, "rb") as f:
                            r = Reading(f)
                            tf.addfile(ti, r)
                except OSError as ex:
                    raise Unreadable(rel, ex) from ex
                rows.append({"p": rel, "o": tf.offset - -(-n // BLOCK) * BLOCK, "n": n, "h": r.h.hexdigest()})
    return w.h.hexdigest(), rows


def set_lock(prefix, name):
    """A lock held while this process pushes one set, so two lanes running at once (owner, 2026-10-26: the slow USB
    disk must not hold up the rest) never push the same set, nor cancel each other's unfinished uploads. Returns the
    open descriptor, or None when another run holds the set. The OS lets go when the process ends, however it ends."""
    os.makedirs(STAGE, exist_ok=True)
    fd = os.open(os.path.join(STAGE, f"{prefix.replace('/', '_')}--{name}.lock"), os.O_RDWR | os.O_CREAT)
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(fd)
        return None
    return fd


def push(src, name, prefix, shard_gb, uploads, force=False):
    fd = set_lock(prefix, name)
    if fd is None:
        print(f"{name}: another run is pushing this set now; left to it", flush=True)
        return False
    try:
        return _push(src, name, prefix, shard_gb, uploads, force)
    finally:
        os.close(fd)


def _push(src, name, prefix, shard_gb, uploads, force):
    s3, bucket = client()
    base = f"{prefix}/{name}"
    m = not force and head(s3, bucket, f"{base}/manifest.json") and get_json(s3, bucket, f"{base}/manifest.json")
    resend = set()                     # files whose shard is never taken as already up
    if m and m["files"]:               # a 0-file manifest (an empty folder pushed by an older run) never blocks a push
        # "complete" is said only after the folder is compared with the stored index: by path and size, and by content
        # for a file written since that push
        rows = {r["p"]: r for r in index_of(s3, bucket, base, zip_ok=True)}
        made = m.get("made")
        since = datetime.datetime.strptime(made, "%Y-%m-%dT%H:%M:%S%z").timestamp() - CHANGED_SLACK if made else None
        listing = walk(src, times=True)
        new = changed(src, listing, rows, since)
        left_out = set(m.get("unreadable") or [])   # listed as left out: news only once they can be read
        new = [r for r in new if r not in left_out or readable(os.path.join(src, r))]
        here = os.path.normcase(m["source"]) == os.path.normcase(os.path.abspath(src))
        if not new:
            print(f"{name}: already complete in the bucket" if here else
                  f"{name}: already complete in the bucket (from {m['source']}); nothing more here", flush=True)
            return True
        size = sum(n for r, n, _ in listing if r in set(new))
        # the same set name on two disks (2026-10-26: 8 names on both G: and H:, 7 of them empty leftovers on G:)
        if not here:
            print(f"{name}: NOT complete: the bucket's {name} came from {m['source']}, and {len(new):,} files here "
                  f"({size / 1e9:.2f} GB) are not in it; push this folder under its own --name", flush=True)
            return False
        gone = set(rows) - {r for r, _, _ in listing}
        if gone:                       # pushing over it would drop those from the bucket's set
            print(f"{name}: NOT complete: {len(new):,} files here are new or changed and {len(gone):,} in the bucket "
                  f"are not here; nothing sent. --force replaces the bucket's set with this folder", flush=True)
            return False
        print(f"{name}: {len(new):,} files ({size / 1e9:.2f} GB) are new or changed since the push; sending them",
              flush=True)
        resend = set(new)
    t0 = time.time()
    # a run cut off mid-shard (a reboot, a kill) leaves that upload's parts in the bucket, billed like files and never
    # finished; this run sends the shard again, so cancel them (only uploads begun before this run, under this set)
    for page in s3.get_paginator("list_multipart_uploads").paginate(Bucket=bucket, Prefix=f"{base}/"):
        for u in page.get("Uploads", []):
            if u["Initiated"].timestamp() < t0:
                s3.abort_multipart_upload(Bucket=bucket, Key=u["Key"], UploadId=u["UploadId"])
                print(f"{name}: cancelled an unfinished upload of {u['Key'].rpartition('/')[2]} from an earlier run",
                      flush=True)
    files = walk(src)
    if not files:                      # an empty folder writes no manifest, so it can never mark a name complete
        print(f"{name}: empty folder, nothing to push", flush=True)
        return True
    shards = plan(files, int(shard_gb * (1 << 30)))
    total = sum(n for _, n in files)
    print(f"{name}: {len(files):,} files, {total / 1e9:.1f} GB, {len(shards)} shards", flush=True)
    os.makedirs(STAGE, exist_ok=True)
    cfg = transfer(uploads)
    done, errors, unreadable, lock = {}, [], [], threading.Lock()
    work = queue.Queue(maxsize=uploads + 1)
    sent = [0]

    def upload():
        while True:
            item = work.get()
            if item is None:
                return
            i, staged, sha, rows, meta = item
            key = f"{base}/shard-{i:05d}.tar"
            for attempt in range(1, SEND_TRIES + 1):
                try:
                    size = os.path.getsize(staged)
                    # the index first: a shard in the bucket always has its index, so a run cut between the two
                    # leaves an index alone (packed and sent again next run), never a shard nothing can read
                    s3.put_object(Bucket=bucket, Key=f"{base}/shard-{i:05d}.idx.json.gz",
                                  Body=gzip.compress(json.dumps(rows).encode()))
                    # a failed multipart upload is aborted by s3transfer, so the next try starts a new one
                    s3.upload_file(staged, bucket, key, ExtraArgs={"Metadata": {**meta, "sha256": sha}}, Config=cfg)
                    h = head(s3, bucket, key)
                    if not h or h["ContentLength"] != size or h["Metadata"].get("sha256") != sha:
                        raise RuntimeError(f"{key} did not check out after upload")
                    os.remove(staged)                  # only the shard this run staged, after the bucket holds it
                    with lock:
                        done[i] = (sha, rows)
                        sent[0] += size
                        rate = sent[0] / max(1e-9, time.time() - t0) / 1e6
                    print(f"{name}: shard {i + 1}/{len(shards)} up ({size / 1e9:.2f} GB, {rate:.0f} MB/s this set)",
                          flush=True)
                    break
                except Exception as ex:  # noqa: BLE001   (one shard's failure is reported with the set, never lost)
                    if attempt < SEND_TRIES:
                        wait = SEND_WAIT << (attempt - 1)
                        print(f"{name}: shard {i + 1}/{len(shards)} failed ({ex!r}); sending it again in {wait} s "
                              f"(try {attempt + 1} of {SEND_TRIES})", flush=True)
                        time.sleep(wait)
                        continue
                    with lock:
                        errors.append(f"shard {i}: {ex!r} (sent {SEND_TRIES} times)")
                    # this run's; the run that resumes the set packs it again. Never raised: a dead uploader
                    # would leave the bounded queue unread and the packer waiting on it
                    with contextlib.suppress(OSError):
                        os.remove(staged)

    threads = [threading.Thread(target=upload, daemon=True) for _ in range(uploads)]
    for t in threads:
        t.start()
    try:
        with Turn([src], f"cloud_store push {name}") as turn:
            for i, part in enumerate(shards):
                meta = stamp(part)
                h = head(s3, bucket, f"{base}/shard-{i:05d}.tar")
                if (h and "sha256" in h["Metadata"] and all(h["Metadata"].get(k) == v for k, v in meta.items())
                        and head(s3, bucket, f"{base}/shard-{i:05d}.idx.json.gz")):
                    # the stamp is counts, bytes and paths only: the content is compared too, for every file under
                    # --force, else for one written since the shard went up
                    rows = get_json(s3, bucket, f"{base}/shard-{i:05d}.idx.json.gz")
                    up = h.get("LastModified")
                    since = None if force or not up else up.timestamp() - CHANGED_SLACK
                    if not resend & {r for r, _ in part} and not changed(
                            src, [(r, n, mtime_of(os.path.join(src, r))) for r, n in part],
                            {r["p"]: r for r in rows}, since):
                        done[i] = (h["Metadata"]["sha256"], rows)
                        print(f"{name}: shard {i + 1}/{len(shards)} already up", flush=True)
                        continue
                if errors:
                    break
                staged = os.path.join(STAGE, f"{name}.shard-{i:05d}.tar")
                while True:
                    try:
                        sha, rows = pack(src, part, staged)
                        break
                    except Unreadable as u:
                        if not os.path.isdir(src) or len(unreadable) >= MAX_UNREADABLE:
                            errors.append(f"{u} (the disk is gone or failing: stopped this set)")
                            break
                        unreadable.append(u.rel)
                        print(f"{name}: UNREADABLE {u}, packing shard {i + 1} without it", flush=True)
                        part = [f for f in part if f[0] != u.rel]
                        meta = stamp(part)     # so a later run packs this shard again and retries the file
                    except RuntimeError as ex:  # a source file changed while packing: a later run packs it again
                        errors.append(f"{ex} (stopped this set)")
                        break
                if errors:
                    if os.path.exists(staged):
                        os.remove(staged)      # the half-packed shard this run staged
                    break
                work.put((i, staged, sha, rows, meta))
                turn.share()
    finally:
        # whatever stopped the loop, the uploaders finish what is queued and end, never left waiting
        for _ in threads:
            work.put(None)
        for t in threads:
            t.join()
    if errors or len(done) != len(shards):
        print(f"{name}: NOT complete, {len(done)}/{len(shards)} shards up; " + "; ".join(errors[:3]), flush=True)
        return False
    index = [{**r, "s": i} for i in sorted(done) for r in done[i][1]]
    s3.put_object(Bucket=bucket, Key=f"{base}/index.jsonl.gz",
                  Body=gzip.compress("\n".join(json.dumps(r) for r in index).encode()))
    manifest = {"set": name, "source": os.path.abspath(src), "files": len(index), "bytes": sum(r["n"] for r in index),
                "unreadable": unreadable,
                "made": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "tool": "tools/cloud_store.py",
                "shards": [{"no": i, "key": f"{base}/shard-{i:05d}.tar", "sha256": done[i][0],
                            "files": len(done[i][1])} for i in sorted(done)]}
    s3.put_object(Bucket=bucket, Key=f"{base}/manifest.json", Body=json.dumps(manifest, indent=1).encode())
    print(f"{name}: COMPLETE, {len(index):,} files, {total / 1e9:.1f} GB in {(time.time() - t0) / 60:.1f} min"
          + (f"; {len(unreadable)} UNREADABLE on the source, listed in the manifest" if unreadable else ""), flush=True)
    return True


def real_dir(e):
    """A folder of its own, not a junction or link to one held (and pushed) where it really lives."""
    st = e.stat(follow_symlinks=False)
    return stat.S_ISDIR(st.st_mode) and not getattr(st, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT


def push_all(parent, prefix, shard_gb, uploads, skip, only, force=False):
    names = sorted(d.name for d in os.scandir(parent) if real_dir(d) and not d.name.startswith("."))
    names = [n for n in names if n not in skip and (not only or n in only)]
    failed = []
    for n in names:
        if not os.path.isdir(parent):
            print(f"push-all {parent}: the disk is gone, stopping before {n}", flush=True)
            failed += names[names.index(n):]
            break
        try:
            ok = push(os.path.join(parent, n), n, prefix, shard_gb, uploads, force)
        except Exception as ex:  # noqa: BLE001   (one set's failure never stops the sets after it)
            print(f"{n}: NOT complete, {ex!r}", flush=True)
            ok = False
        if not ok:
            failed.append(n)
    print(f"push-all {parent}: {len(names) - len(failed)}/{len(names)} sets complete"
          + (f"; not complete: {', '.join(failed)}" if failed else ""), flush=True)
    return not failed


def index_of(s3, bucket, base, zip_ok=False):
    body = s3.get_object(Bucket=bucket, Key=f"{base}/index.jsonl.gz")["Body"].read()
    rows = [json.loads(line) for line in gzip.decompress(body).decode().splitlines()]
    if rows and "z" in rows[0] and not zip_ok:
        raise SystemExit(f"{base} is a published zip kept whole (mirror): read it with presign, then pull-urls")
    return rows


def inside(to, rel):
    """Where `rel` (a path from the index) lands under `to`; refused if it would land anywhere else."""
    parts = rel.split("/")
    if not rel or rel.startswith(("/", "\\")) or ":" in parts[0] or any(p in ("", ".", "..") for p in parts):
        raise ValueError(f"refusing path from the bucket: {rel!r}")
    root = os.path.realpath(to)
    dest = os.path.realpath(os.path.join(root, *parts))
    if os.path.commonpath([root, dest]) != root:
        raise ValueError(f"refusing path from the bucket: {rel!r}")
    return dest


def pull(name, to, prefix, match, local=None):
    """Bring a set (or the files a glob matches) back, each file checked against its sha256."""
    s3, bucket = store(local)
    base = f"{prefix}/{name}"
    want = {r["p"]: r for r in index_of(s3, bucket, base) if not match or fnmatch.fnmatch(r["p"], match)}
    got = bad = 0
    for s in sorted({r["s"] for r in want.values()}):
        body = s3.get_object(Bucket=bucket, Key=f"{base}/shard-{s:05d}.tar")["Body"]
        with tarfile.open(fileobj=body, mode="r|") as tf:
            for m in tf:
                r = want.get(m.name)
                if r is None or not m.isfile():
                    continue
                dest = inside(to, m.name)
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                h, src = hashlib.sha256(), tf.extractfile(m)
                with open(dest, "wb") as f:
                    while b := src.read(1 << 20):
                        h.update(b)
                        f.write(b)
                got += 1
                if h.hexdigest() != r["h"]:
                    bad += 1
                    print(f"MISMATCH {m.name}", flush=True)
    print(f"{name}: pulled {got:,} of {len(want):,} files to {to}; {bad} failed their sha256", flush=True)
    return got == len(want) and not bad


def presign(name, prefix, matches, excludes, hours, out):
    """A plan for a box that must not hold the bucket's key (an AWS GPU box filling its drive, 2026-11-05): each
    shard the globs need, as a download link signed here and good for `hours`, with the files wanted from it and
    their sha256. `excludes` (globs) keep files out, e.g. the CT test scans, which never go to a rented box
    (docs/REMOTE.md). `pull-urls` on the box reads it. A link is a credential for its lifetime, so none is printed."""
    s3, bucket = client()
    base = f"{prefix}/{name}"
    life = int(hours * 3600)

    def keep(p):
        return (not matches or any(fnmatch.fnmatch(p, m) for m in matches)) and \
            not any(fnmatch.fnmatch(p, x) for x in excludes)
    m = head(s3, bucket, f"{base}/manifest.json") and get_json(s3, bucket, f"{base}/manifest.json")
    if m and m.get("kind") == "zip":
        # one link to the whole archive, and only the members kept: pull-urls asks for nothing else (zip_runs)
        files = [r for r in index_of(s3, bucket, base, zip_ok=True) if keep(r["p"])]
        plan = {"set": base, "kind": "zip", "bytes": m["bytes"],
                "expires": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() + life)), "files": files,
                "url": s3.generate_presigned_url("get_object", ExpiresIn=life,
                                                 Params={"Bucket": bucket, "Key": m["key"]})}
        with open(out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(plan, f)
        print(f"{base}: {len(files):,} of {m['files']:,} members, {sum(r['c'] for r in files) / 1e9:.2f} GB, by range "
              f"from one archive; link good until {plan['expires']}; plan {out}")
        return bool(files)
    shards = {}
    for r in index_of(s3, bucket, base):
        if keep(r["p"]):
            shards.setdefault(r["s"], []).append({"p": r["p"], "n": r["n"], "h": r["h"]})
    plan = {"set": base, "expires": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() + life)),
            "shards": [{"s": s, "files": files,
                        "url": s3.generate_presigned_url("get_object", ExpiresIn=life,
                                                         Params={"Bucket": bucket, "Key": f"{base}/shard-{s:05d}.tar"})}
                       for s, files in sorted(shards.items())]}
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(plan, f)
    n = sum(len(x["files"]) for x in plan["shards"])
    gb = sum(r["n"] for x in plan["shards"] for r in x["files"]) / 1e9
    print(f"{base}: {n:,} files, {gb:.2f} GB in {len(shards)} shards; links good until {plan['expires']}; plan {out}")
    return n > 0


def pull_urls(plan_file, to, jobs):
    """A `presign` plan's files onto this box, `jobs` shards at a time, with no key: each file is written beside
    itself and renamed once its sha256 matches, so a rerun keeps every file already there at its full size and
    fetches only the shards still missing one."""
    import urllib.request
    plan = json.load(open(plan_file, encoding="utf-8"))
    if plan.get("kind") == "zip":
        return pull_zip(plan, to, jobs)
    lock = threading.Lock()
    tally = {"bytes": 0, "files": 0, "bad": 0, "failed": 0}
    t0 = time.time()

    def have(r):
        dest = inside(to, r["p"])
        return os.path.isfile(dest) and os.path.getsize(dest) == r["n"]

    def one(shard):
        want = {r["p"]: r for r in shard["files"] if not have(r)}
        if not want:
            return
        for attempt in range(1, PULL_TRIES + 1):
            try:
                with urllib.request.urlopen(shard["url"], timeout=120) as body, \
                        tarfile.open(fileobj=body, mode="r|") as tf:
                    for m in tf:
                        r = want.get(m.name)
                        if r is None or not m.isfile():
                            continue
                        dest = inside(to, m.name)
                        os.makedirs(os.path.dirname(dest), exist_ok=True)
                        h, src, part = hashlib.sha256(), tf.extractfile(m), dest + ".part"
                        with open(part, "wb") as f:
                            while b := src.read(READ):
                                h.update(b)
                                f.write(b)
                        ok = h.hexdigest() == r["h"]
                        if ok:
                            os.replace(part, dest)
                        else:
                            os.remove(part)
                        with lock:
                            tally["bytes"] += r["n"]
                            tally["files"] += ok
                            tally["bad"] += not ok
                        if not ok:
                            print(f"MISMATCH {m.name}", flush=True)
                break
            except Exception as ex:  # noqa: BLE001  a dropped link is retried; the shard fails after PULL_TRIES
                print(f"shard {shard['s']}: try {attempt} failed: {type(ex).__name__}: {ex}", flush=True)
                want = {p: r for p, r in want.items() if not have(r)}
                if attempt == PULL_TRIES:
                    with lock:
                        tally["failed"] += 1
                else:
                    time.sleep(min(60, 5 * (2 ** (attempt - 1))))
        with lock:
            secs = time.time() - t0
            print(f"shard {shard['s']} done: {tally['bytes'] / 1e9:.1f} GB so far, "
                  f"{tally['bytes'] / 1e6 / max(secs, 1e-9):.0f} MB/s", flush=True)

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(one, plan["shards"]))
    total = sum(len(x["files"]) for x in plan["shards"])
    missing = sum(not have(r) for x in plan["shards"] for r in x["files"])
    secs = time.time() - t0
    print(f"{plan['set']}: {tally['files']:,} files fetched ({tally['bytes'] / 1e9:.2f} GB in {secs:.0f} s, "
          f"{tally['bytes'] / 1e6 / max(secs, 1e-9):.0f} MB/s), {total - missing:,} of {total:,} in place; "
          f"{tally['bad']} failed their sha256, {tally['failed']} shards failed", flush=True)
    return missing == 0 and not tally["bad"]


# ---------------------------------------------------------------- published zip archives, kept whole (kind "zip")
UA = {"User-Agent": "raidiology-data/1.0"}
ZIP_PART = 64 << 20            # bytes per part of a mirrored archive (B2 takes up to 10,000 parts: 640 GB)
ZIP_RUN = 64 << 20             # at most this many bytes in one range request of pull-urls


class Source:
    """A file on a web server read by byte range, with retries. Without `size` its address is resolved first (a HEAD,
    redirects followed), and again when a signed address it was sent to expires; a presigned link is used as given."""

    def __init__(self, url, size=None):
        self.url = url
        self.where, self.size = (url, size) if size is not None else self._resolve()

    def _resolve(self):
        import urllib.request
        with urllib.request.urlopen(urllib.request.Request(self.url, method="HEAD", headers=UA), timeout=60) as r:
            return r.geturl(), int(r.headers["Content-Length"])

    def get(self, lo, hi):
        import urllib.error
        import urllib.request
        hi = min(hi, self.size)
        for attempt in range(1, 7):
            try:
                req = urllib.request.Request(self.where, headers={**UA, "Range": f"bytes={lo}-{hi - 1}"})
                with urllib.request.urlopen(req, timeout=300) as r:
                    if r.status != 206 and not (lo == 0 and hi == self.size):
                        raise OSError(f"the server sent the whole file (HTTP {r.status}), not bytes {lo}-{hi - 1}")
                    data = r.read(hi - lo)
                if len(data) != hi - lo:
                    raise OSError(f"short read: {len(data)} of {hi - lo} bytes")
                return data
            except OSError as ex:  # URLError, HTTPError and timeouts are all OSErrors
                if attempt == 6:
                    raise
                if isinstance(ex, urllib.error.HTTPError) and ex.code in (403, 410) and self.url != self.where:
                    with contextlib.suppress(OSError):
                        self.where = self._resolve()[0]
                time.sleep(min(60, 2 ** attempt))


class _BucketFile(io.RawIOBase):
    """An object in the bucket as a seekable file, each read one ranged GET (for zipfile's central directory)."""

    def __init__(self, s3, bucket, key, size):
        self.s3, self.bucket, self.key, self.size, self.pos = s3, bucket, key, size, 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        data = self.s3.get_object(Bucket=self.bucket, Key=self.key,
                                  Range=f"bytes={self.pos}-{self.pos + n - 1}")["Body"].read()
        b[:len(data)] = data
        self.pos += len(data)
        return len(data)


def zip_rows(infos, end):
    """A zip's members as index rows: p path, o local header offset, e where the next entry (for the last one, the
    central directory at `end`) begins, so the member's header, data and descriptor are exactly bytes [o, e); c
    compressed size, n size, crc, z method. Folder entries take bytes too: they set an `e`, then are dropped."""
    infos = sorted(infos, key=lambda i: i.header_offset)
    ends = [i.header_offset for i in infos[1:]] + [end]
    return [{"p": i.filename, "o": i.header_offset, "e": e, "c": i.compress_size, "n": i.file_size,
             "crc": f"{i.CRC:08x}", "z": i.compress_type} for i, e in zip(infos, ends) if not i.is_dir()]


def _zip_index(s3, bucket, base, key, size, name, url, md5):
    """The archive's own central directory as the set's index, then the manifest last (kind "zip")."""
    with zipfile.ZipFile(io.BufferedReader(_BucketFile(s3, bucket, key, size), buffer_size=1 << 20)) as z:
        rows = zip_rows(z.infolist(), z.start_dir)
    s3.put_object(Bucket=bucket, Key=f"{base}/index.jsonl.gz",
                  Body=gzip.compress("\n".join(json.dumps(r) for r in rows).encode()))
    manifest = {"set": name, "kind": "zip", "key": key, "source": url, "md5": md5, "bytes": size, "files": len(rows),
                "made": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "tool": "tools/cloud_store.py"}
    s3.put_object(Bucket=bucket, Key=f"{base}/manifest.json", Body=json.dumps(manifest, indent=1).encode())
    print(f"{name}: COMPLETE, {len(rows):,} members, {size / 1e9:.1f} GB", flush=True)
    return True


def mirror_plan(url, name, prefix, md5, hours, out):
    """Step 1 of copying a published zip into the bucket unchanged, run here, where the key is. Owner, 2026-11-06:
    "Why would I want to be sending gigs through my internet as some kind of highway messenger when you could go
    direct?" So the archive goes publisher -> AWS box -> bucket and never through this PC: this step starts (or goes
    on with) the bucket's multipart upload and signs one upload link per part, good for `hours`; `relay` on the box
    sends each part through its link; `mirror-finish`, here again, finishes the upload. The key never leaves this PC,
    and a link can add only its own part to this one upload. The archive (TotalSegmentator v3.0.0) holds the CT test
    scans: they pass through the box's memory to the bucket and are never written to its drive (the plan's `exclude`
    has no say here; presign's does, for every later read).

      <prefix>/<set>/archive.zip     the publisher's file, unchanged
      <prefix>/<set>/index.jsonl.gz  every member: p path, o local header offset, e where the next entry begins,
                                     c compressed size, n size, crc, z method
      <prefix>/<set>/manifest.json   kind, key, source, md5, bytes, files; written last"""
    s3, bucket = client()
    base = f"{prefix}/{name}"
    key = f"{base}/archive.zip"
    want = md5.lower().removeprefix("md5:")
    if head(s3, bucket, f"{base}/manifest.json"):
        print(f"{name}: already complete in the bucket", flush=True)
        return True
    src = Source(url)
    n = -(-src.size // ZIP_PART)
    assert n <= 10_000, n
    upload_id, up = None, []
    for page in s3.get_paginator("list_multipart_uploads").paginate(Bucket=bucket, Prefix=key):
        for u in page.get("Uploads", []):
            if u["Key"] != key:
                continue
            if upload_id is None:
                upload_id = u["UploadId"]
            else:                          # a second unfinished one is billed and never used: cancel it
                s3.abort_multipart_upload(Bucket=bucket, Key=key, UploadId=u["UploadId"])
    if upload_id:
        for page in s3.get_paginator("list_parts").paginate(Bucket=bucket, Key=key, UploadId=upload_id):
            up += [p["PartNumber"] for p in page.get("Parts", [])
                   if p["Size"] == min(ZIP_PART, src.size - (p["PartNumber"] - 1) * ZIP_PART)]
    else:
        upload_id = s3.create_multipart_upload(Bucket=bucket, Key=key, Metadata={"md5": want, "source": url})["UploadId"]
    life = int(hours * 3600)
    plan = {"set": base, "name": name, "key": key, "upload_id": upload_id, "source": url, "size": src.size,
            "part": ZIP_PART, "md5": want, "up": sorted(up),
            "expires": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() + life)),
            "parts": [{"n": k, "url": s3.generate_presigned_url("upload_part", ExpiresIn=life, Params={
                "Bucket": bucket, "Key": key, "UploadId": upload_id, "PartNumber": k})}
                for k in range(1, n + 1) if k not in up]}
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(plan, f)
    print(f"{name}: {src.size / 1e9:.1f} GB in {n} parts of {ZIP_PART >> 20} MB, {len(up)} up already; links good "
          f"until {plan['expires']}; plan {out} (its links are a credential for that long: none is printed)", flush=True)
    return True


def relay(plan_file, jobs, out):
    """Step 2, on an AWS box with no key: the publisher's file read by range, `jobs` parts at a time, each part's md5
    taken and the whole file's md5 taken in order, and each part not yet in the bucket sent through its signed link
    (the bucket's ETag for it must be its md5). `out` (each part's md5, then the whole file's) is rewritten after every
    part, so a rerun sends only the parts still missing. Nothing is written but `out`. True when the md5 is the
    published one."""
    import urllib.request
    plan = json.load(open(plan_file, encoding="utf-8"))
    src = Source(plan["source"])
    if src.size != plan["size"]:
        raise SystemExit(f"the source is {src.size:,} bytes now, the plan says {plan['size']:,}")
    size, step = plan["size"], plan["part"]
    n = -(-size // step)
    links = {p["n"]: p["url"] for p in plan["parts"]}
    res = {"md5": None, "parts": {}, "sent": []}
    if os.path.exists(out):
        with open(out, encoding="utf-8") as f:
            old = json.load(f)
        res["parts"], res["sent"] = old.get("parts", {}), old.get("sent", [])
    sent = set(res["sent"]) | set(plan["up"])
    lost = [k for k in range(1, n + 1) if k not in sent and k not in links]
    if lost:
        raise SystemExit(f"no link for parts {lost[:5]}: make a new plan (mirror-plan)")
    # The whole file's md5 takes the parts in order, but nothing else waits on that order: a part is read, sent and
    # then held until the parts before it are hashed. The first relay of v3.0.0 (2026-11-06) hashed each part before
    # sending it and read no further until its turn came: one slow range from the publisher left the other 15
    # connections idle, 4.7 MB/s on average against 18 MB/s with all of them moving. A part is begun only while it is
    # fewer than `ahead` parts past the hash, so at most ahead + jobs parts are held (48 + 16 = 3 GB at 64 MB).
    md5, nxt, held, failed, moved, fin, t0 = hashlib.md5(), [1], {}, [], [0, 0], [0], time.time()
    ahead = max(48, 2 * jobs)
    cv = threading.Condition()

    def save():
        with open(out + ".tmp", "w", encoding="utf-8", newline="\n") as f:
            json.dump(res, f)
        os.replace(out + ".tmp", out)

    def part(k):
        with cv:
            while k - nxt[0] >= ahead and not failed:
                cv.wait()
            if failed:
                return
        lo = (k - 1) * step
        data = src.get(lo, lo + step)
        mine = hashlib.md5(data).hexdigest()
        if k not in sent:
            for attempt in range(1, SEND_TRIES + 1):
                try:
                    req = urllib.request.Request(links[k], data=data, method="PUT", headers=UA)
                    with urllib.request.urlopen(req, timeout=600) as r:
                        etag = r.headers.get("ETag", "").strip('"')
                    if etag != mine:
                        raise OSError(f"part {k}: the bucket's ETag {etag} is not the part's md5 {mine}")
                    break
                except OSError:
                    if attempt == SEND_TRIES:
                        raise
                    time.sleep(SEND_WAIT // 6 * attempt)
        with cv:
            res["parts"][str(k)] = mine
            if k not in sent:
                res["sent"].append(k)
                moved[1] += len(data)
            moved[0] += len(data)
            held[k] = data
            while nxt[0] in held:
                md5.update(held.pop(nxt[0]))
                nxt[0] += 1
            cv.notify_all()
            save()
            fin[0] += 1
            if fin[0] % 16 == 0 or fin[0] == n:
                secs = max(1e-9, time.time() - t0)
                print(f"{fin[0]} of {n} parts hashed and sent, {moved[0] / 1e9:.1f} GB read, {moved[1] / 1e9:.1f} GB "
                      f"sent, {moved[0] / 1e6 / secs:.0f} MB/s", flush=True)

    def guarded(k):
        if failed:
            return
        try:
            part(k)
        except Exception as ex:  # noqa: BLE001  stops the copy; what is sent stays sent for the next run
            with cv:
                failed.append(f"part {k}: {ex!r}")
                cv.notify_all()

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(guarded, range(1, n + 1)))
    if failed:
        save()
        print(f"NOT complete: {'; '.join(failed[:3])}; run again to go on", flush=True)
        return False
    assert nxt[0] == n + 1 and not held, (nxt[0], sorted(held))
    res["md5"] = md5.hexdigest()
    save()
    ok = res["md5"] == plan["md5"]
    print(f"relayed {n} parts in {(time.time() - t0) / 60:.1f} min, md5 {res['md5']}: "
          + ("the published one" if ok else f"NOT the published {plan['md5']}"), flush=True)
    return ok


def mirror_finish(plan_file, result_file):
    """Step 3, here, with the key: the whole file's md5 the box read must be the published one, and the bucket's own
    list of parts (never the box's word) must hold every part at its size with the md5 the box read for it. Then the
    upload is finished, and the archive's central directory goes up as the index, the manifest last. A wrong md5
    cancels the upload; a part missing or wrong leaves it for another relay."""
    plan = json.load(open(plan_file, encoding="utf-8"))
    res = json.load(open(result_file, encoding="utf-8"))
    s3, bucket = client()
    key, size, step, name = plan["key"], plan["size"], plan["part"], plan["name"]
    n = -(-size // step)
    if head(s3, bucket, f"{plan['set']}/manifest.json"):
        print(f"{name}: already complete in the bucket", flush=True)
        return True
    h = head(s3, bucket, key)
    if h and h["ContentLength"] == size and h["Metadata"].get("md5") == plan["md5"] and res.get("md5") == plan["md5"]:
        print(f"{name}: the archive is up already; writing its index", flush=True)
        return _zip_index(s3, bucket, plan["set"], key, size, name, plan["source"], plan["md5"])
    if res.get("md5") != plan["md5"]:
        if res.get("md5"):
            s3.abort_multipart_upload(Bucket=bucket, Key=key, UploadId=plan["upload_id"])
            print(f"{name}: MD5 MISMATCH, the box read {res['md5']}, {plan['md5']} is published; upload cancelled",
                  flush=True)
        else:
            print(f"{name}: the relay has not finished (no md5 yet); run it again", flush=True)
        return False
    parts = {}
    for page in s3.get_paginator("list_parts").paginate(Bucket=bucket, Key=key, UploadId=plan["upload_id"]):
        for p in page.get("Parts", []):
            parts[p["PartNumber"]] = p
    wrong = [k for k in range(1, n + 1) if k not in parts or parts[k]["Size"] != min(step, size - (k - 1) * step)
             or parts[k]["ETag"].strip('"') != res["parts"].get(str(k))]
    if wrong:
        print(f"{name}: NOT complete, {len(wrong)} of {n} parts missing or not what the box read "
              f"(first {wrong[:5]}); run the relay again", flush=True)
        return False
    s3.complete_multipart_upload(Bucket=bucket, Key=key, UploadId=plan["upload_id"], MultipartUpload={
        "Parts": [{"PartNumber": k, "ETag": parts[k]["ETag"]} for k in range(1, n + 1)]})
    h = head(s3, bucket, key)
    if not h or h["ContentLength"] != size:
        print(f"{name}: the finished archive is not {size:,} bytes in the bucket", flush=True)
        return False
    print(f"{name}: archive up, {n} parts, md5 {plan['md5']} as published", flush=True)
    return _zip_index(s3, bucket, plan["set"], key, size, name, plan["source"], plan["md5"])


def _relay_selftest(tmp):
    """relay against a pretend publisher and a pretend bucket on this PC: every part lands, the md5 is the file's, a
    rerun sends nothing, and a plan with the wrong md5 says so."""
    import http.server
    blob = os.urandom(5 * 1000 + 17)
    store_parts, puts = {}, [0]

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_HEAD(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(blob)))
            self.end_headers()

        def do_GET(self):
            a, b = (int(x) for x in self.headers["Range"].removeprefix("bytes=").split("-"))
            if a == 0:
                time.sleep(0.4)            # the first part slowest: the rest are read, sent and held, the md5 waits
            body = blob[a:b + 1]
            self.send_response(206)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_PUT(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            store_parts[int(self.path.rsplit("/", 1)[1])] = body
            puts[0] += 1
            self.send_response(200)
            self.send_header("ETag", '"%s"' % hashlib.md5(body).hexdigest())
            self.send_header("Content-Length", "0")
            self.end_headers()

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        base_url = "http://127.0.0.1:%d" % srv.server_address[1]
        step = 1000
        n = -(-len(blob) // step)
        plan = {"source": base_url + "/file.zip", "size": len(blob), "part": step, "md5": hashlib.md5(blob).hexdigest(),
                "up": [], "parts": [{"n": k, "url": f"{base_url}/part/{k}"} for k in range(1, n + 1)]}
        pf, rf = os.path.join(tmp, "plan.json"), os.path.join(tmp, "relay.json")
        with open(pf, "w", encoding="utf-8") as f:
            json.dump(plan, f)
        with contextlib.redirect_stdout(io.StringIO()):
            assert relay(pf, 3, rf)
        assert b"".join(store_parts[k] for k in range(1, n + 1)) == blob and puts[0] == n, (puts, sorted(store_parts))
        with open(rf, encoding="utf-8") as f:
            res = json.load(f)
        assert res["md5"] == plan["md5"] and sorted(res["sent"]) == list(range(1, n + 1))
        assert all(res["parts"][str(k)] == hashlib.md5(store_parts[k]).hexdigest() for k in range(1, n + 1))
        with contextlib.redirect_stdout(io.StringIO()):
            assert relay(pf, 3, rf)
        assert puts[0] == n, puts                  # a rerun reads again for the md5 but sends nothing
        with open(pf, "w", encoding="utf-8") as f:
            json.dump(dict(plan, md5="0" * 32), f)
        with contextlib.redirect_stdout(io.StringIO()):
            assert not relay(pf, 3, os.path.join(tmp, "relay2.json"))
    finally:
        srv.shutdown()
    return n


def zip_runs(files, limit=ZIP_RUN):
    """The members to fetch as runs of neighbours in the archive, one byte range each: a member joins the run before
    it only when it begins exactly where that run's last member ends (its `e`), so a range holds the kept members'
    bytes and nothing else, never a byte of a member left out (the CT test scans, which never go to a rented box)."""
    runs = []
    for r in sorted(files, key=lambda r: r["o"]):
        if runs and r["o"] == runs[-1][-1]["e"] and r["e"] - runs[-1][0]["o"] <= limit:
            runs[-1].append(r)
        else:
            runs.append([r])
    return runs


def run_range(run):
    """The bytes [lo, hi) one request asks for: the run's first header to where its last member ends."""
    return run[0]["o"], run[-1]["e"]


def take(buf, lo, run, to):
    """Each member of a run out of `buf` (the archive's bytes from `lo`), inflated, checked against its size and
    CRC-32 and written beside itself, renamed once whole. Returns (files written, bytes, members that failed)."""
    wrote = size = 0
    bad = []
    for r in run:
        p = r["o"] - lo
        if p < 0 or r["e"] - lo > len(buf) or buf[p:p + 4] != b"PK\x03\x04":
            raise OSError(f"no whole member {r['p']} at {r['o']} in bytes {lo}-{lo + len(buf)}")
        nlen, xlen = struct.unpack("<HH", buf[p + 26:p + 30])
        start = p + 30 + nlen + xlen
        if start + r["c"] > r["e"] - lo:
            raise OSError(f"{r['p']}: its data runs past where the next entry begins")
        raw = buf[start:start + r["c"]]
        if r["z"] == zipfile.ZIP_STORED:
            data = raw
        elif r["z"] == zipfile.ZIP_DEFLATED:
            data = zlib.decompress(raw, -15)
        else:
            raise OSError(f"{r['p']}: compression method {r['z']} is not read here")
        if len(data) != r["n"] or f"{zlib.crc32(data):08x}" != r["crc"]:
            bad.append(r["p"])
            continue
        dest = inside(to, r["p"])
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        with open(dest + ".part", "wb") as f:
            f.write(data)
        os.replace(dest + ".part", dest)
        wrote += 1
        size += len(data)
    return wrote, size, bad


def pull_zip(plan, to, jobs):
    """A zip `presign` plan's members onto this box, by byte range from the one archive link: runs of neighbouring
    members (zip_runs), `jobs` at a time. A rerun keeps every member already there at its full size."""
    src = Source(plan["url"], size=plan["bytes"])

    def have(r):
        dest = inside(to, r["p"])
        return os.path.isfile(dest) and os.path.getsize(dest) == r["n"]
    runs = zip_runs([r for r in plan["files"] if not have(r)])
    lock = threading.Lock()
    tally = {"files": 0, "bytes": 0, "bad": [], "failed": 0, "runs": 0}
    t0 = time.time()

    def one(run):
        for attempt in range(1, SEND_TRIES + 1):
            try:
                lo, hi = run_range(run)
                wrote, size, bad = take(src.get(lo, hi), lo, run, to)
                break
            except Exception as ex:  # noqa: BLE001  a dropped link is retried; the run fails after SEND_TRIES
                print(f"members from {run[0]['p']}: try {attempt} failed: {type(ex).__name__}: {ex}", flush=True)
                if attempt == SEND_TRIES:
                    with lock:
                        tally["failed"] += 1
                    return
                time.sleep(SEND_WAIT // 6 * attempt)
        with lock:
            tally["files"] += wrote
            tally["bytes"] += size
            tally["bad"] += bad
            tally["runs"] += 1
            for p in bad:
                print(f"MISMATCH {p}", flush=True)
            if tally["runs"] % 100 == 0:
                print(f"{tally['runs']} of {len(runs)} ranges, {tally['bytes'] / 1e9:.1f} GB, "
                      f"{tally['bytes'] / 1e6 / max(1e-9, time.time() - t0):.0f} MB/s", flush=True)

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(one, runs))
    missing = sum(not have(r) for r in plan["files"])
    secs = time.time() - t0
    print(f"{plan['set']}: {tally['files']:,} members fetched ({tally['bytes'] / 1e9:.2f} GB in {secs:.0f} s, "
          f"{tally['bytes'] / 1e6 / max(secs, 1e-9):.0f} MB/s), {len(plan['files']) - missing:,} of "
          f"{len(plan['files']):,} in place; {len(tally['bad'])} failed their CRC, {tally['failed']} ranges failed",
          flush=True)
    return missing == 0 and not tally["bad"]


def cat(name, path, out, prefix, local=None):
    """One file by byte range from its shard, nothing else downloaded."""
    s3, bucket = store(local)
    base = f"{prefix}/{name}"
    r = next((x for x in index_of(s3, bucket, base) if x["p"] == path), None)
    if r is None:
        sys.exit(f"{path} is not in {base}")
    data = b""
    if r["n"]:
        data = s3.get_object(Bucket=bucket, Key=f"{base}/shard-{r['s']:05d}.tar",
                             Range=f"bytes={r['o']}-{r['o'] + r['n'] - 1}")["Body"].read()
    ok = hashlib.sha256(data).hexdigest() == r["h"]
    if out:
        with open(out, "wb") as f:
            f.write(data)
    else:
        sys.stdout.buffer.write(data)
    print(f"{path}: {len(data):,} bytes from shard {r['s']}, sha256 {'ok' if ok else 'MISMATCH'}", file=sys.stderr)
    return ok


def verify(name, prefix, sample, local=None):
    """A complete set checked against its source: `sample` files picked at random, each read back from the bucket by
    byte range and compared, by sha256, with the index and with the file still on the source disk."""
    import random
    s3, bucket = store(local)
    base = f"{prefix}/{name}"
    src = get_json(s3, bucket, f"{base}/manifest.json")["source"]
    rows = index_of(s3, bucket, base)
    picked = random.sample(rows, min(sample, len(rows)))
    bad = 0
    for r in picked:
        data = b""
        if r["n"]:
            data = s3.get_object(Bucket=bucket, Key=f"{base}/shard-{r['s']:05d}.tar",
                                 Range=f"bytes={r['o']}-{r['o'] + r['n'] - 1}")["Body"].read()
        got = hashlib.sha256(data).hexdigest()
        here = sha_of(os.path.join(src, r["p"])) if os.path.isdir(src) else None
        if got != r["h"] or (here and here != got):
            bad += 1
            print(f"MISMATCH {r['p']}: bucket {got[:12]} index {r['h'][:12]} source {(here or '-')[:12]}", flush=True)
    print(f"{name}: {len(picked) - bad} of {len(picked)} sampled files match the index"
          + (" and the source" if os.path.isdir(src) else " (source not mounted)") + f", of {len(rows):,} in the set")
    return not bad


def sha_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(READ):
            h.update(b)
    return h.hexdigest()


def fetch(name, prefix, to, s3=None, bucket=None):
    """A complete set's bundles copied from the bucket into `to`, laid out as the bucket is (<prefix>/<set>/...), for a
    cold disk (owner, 2026-10-27: G: holds the same 1 GB bundles, so moving it is a few thousand big sequential
    files, not millions of small ones). The next FETCH_AHEAD shards come down to STAGE on many connections while one
    is written to `to` in one sequential copy (kind to an SMR disk); every shard is checked against the manifest's
    sha256 first, then again as written to `to`, after it is flushed to that disk. manifest.json is written last.
    Nothing in `to` is taken on trust, a manifest.json there included: every run checks each shard already in `to`
    against the bucket's manifest (re-reading it) and fetches any that is missing or wrong, so a run cut short, or
    a power loss after the manifest landed and before a shard did, goes on to a whole, checked copy. A disk that takes
    a shard slower than SLOW_WRITE is left idle for a while (REST) so an SMR disk's write cache can drain."""
    import shutil

    from boto3.s3.transfer import TransferConfig
    if s3 is None:
        s3, bucket = client()
    base = f"{prefix}/{name}"
    dest = os.path.join(to, prefix, name)
    if os.path.isfile(os.path.join(dest, "manifest.json")):
        print(f"{name}: bundles already in {dest}; checking each against the bucket's manifest", flush=True)
    raw = s3.get_object(Bucket=bucket, Key=f"{base}/manifest.json")["Body"].read()
    m = json.loads(raw)
    os.makedirs(dest, exist_ok=True)
    os.makedirs(STAGE, exist_ok=True)
    cfg = TransferConfig(multipart_threshold=64 << 20, multipart_chunksize=64 << 20, max_concurrency=16)
    t0, moved = time.time(), [0]

    def down(s):
        """The shard staged and checked, or None when it is already in `to` whole; raises when it does not check."""
        final = os.path.join(dest, s["key"].rpartition("/")[2])
        if os.path.isfile(final) and sha_of(final) == s["sha256"]:
            return None
        staged = os.path.join(STAGE, f"fetch--{prefix}--{name}--{s['key'].rpartition('/')[2]}")
        for t in range(FETCH_TRIES):
            try:
                s3.download_file(bucket, s["key"], staged, Config=cfg)
                break
            except Exception:                           # botocore's own tries are spent; a fresh download may get through
                if os.path.exists(staged):
                    os.remove(staged)
                if t + 1 == FETCH_TRIES:
                    raise
                print(f"{name}: {s['key']} did not come down, try {t + 2} of {FETCH_TRIES} in {SEND_WAIT << t} s",
                      flush=True)
                time.sleep(SEND_WAIT << t)
        if sha_of(staged) != s["sha256"]:
            os.remove(staged)
            raise RuntimeError(f"{s['key']} came down with the wrong sha256")
        return staged

    shards = m["shards"]
    rest_owed()
    with ThreadPoolExecutor(FETCH_AHEAD) as ex:
        ahead = [ex.submit(down, s) for s in shards[:FETCH_AHEAD]]
        staged = None
        try:
            for i, s in enumerate(shards):
                try:
                    staged = ahead.pop(0).result()
                except Exception as e:  # noqa: BLE001   (reported with the set; the cold copy stays incomplete)
                    print(f"{name}: NOT copied, {e!r}", flush=True)
                    return False
                if i + FETCH_AHEAD < len(shards):
                    ahead.append(ex.submit(down, shards[i + FETCH_AHEAD]))
                final = os.path.join(dest, s["key"].rpartition("/")[2])
                if staged:
                    t = time.time()
                    shutil.copyfile(staged, final + ".part")
                    with open(final + ".part", "rb+") as f:
                        os.fsync(f.fileno())               # on the disk, not in its cache, before it counts
                    size = os.path.getsize(final + ".part")
                    rate = size / max(1e-9, time.time() - t)
                    if sha_of(final + ".part") != s["sha256"]:
                        os.remove(final + ".part")
                        os.remove(staged)                  # a rerun downloads it again; 2 GB is not left on STAGE
                        print(f"{name}: NOT copied, {s['key']} did not check out as written to {dest}", flush=True)
                        return False
                    os.replace(final + ".part", final)
                    os.remove(staged)
                    moved[0] += size
                    if size >= PACE_MIN:
                        if rate < SLOW_WRITE:
                            wait = min(REST[1], REST[0] << _slow[0])
                            _slow[0] += 1
                            took = f"{name}: {to} took {s['key'].rpartition('/')[2]} at {rate / 1e6:.1f} MB/s"
                            if i + 1 < len(shards):
                                print(f"{took}; resting it {wait // 60} min so its write cache can drain", flush=True)
                                time.sleep(wait)
                            else:
                                _owed[0] = wait
                                print(f"{took}; it rests {wait // 60} min before the next set", flush=True)
                        else:
                            _slow[0] = 0
                idx = s["key"].replace(".tar", ".idx.json.gz")
                durable(os.path.join(dest, idx.rpartition("/")[2]), s3.get_object(Bucket=bucket, Key=idx)["Body"].read())
                if (i + 1) % 10 == 0 or i + 1 == len(shards):
                    print(f"{name}: {i + 1}/{len(shards)} shards in {dest} "
                          f"({moved[0] / max(1e-9, time.time() - t0) / 1e6:.0f} MB/s)", flush=True)
        finally:
            if staged and os.path.exists(staged):       # the shard being written when the disk went, say
                os.remove(staged)
            for f in ahead:                             # a set that stops leaves nothing it downloaded staged
                f.cancel()
            for f in ahead:
                if not f.cancelled() and f.exception() is None and f.result():
                    os.remove(f.result())
    durable(os.path.join(dest, "index.jsonl.gz"), s3.get_object(Bucket=bucket, Key=f"{base}/index.jsonl.gz")["Body"].read())
    durable(os.path.join(dest, "manifest.json"), raw)
    print(f"{name}: bundles in {dest}, {len(shards)} shards checked by sha256 as written there", flush=True)
    return True


def durable(path, data):
    """`data` written to `path` and flushed to the disk before this returns, whole or not at all: it goes to a .tmp
    beside it first and is renamed over `path`, so a power cut never leaves a torn manifest.json or .wanted.json
    (hswarm_review of 92e3118). Flushing the renamed file afterwards commits NTFS's log, the rename with it."""
    with open(path + ".tmp", "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(path + ".tmp", path)
    with open(path, "rb+") as f:
        os.fsync(f.fileno())


def localize(parent, to, prefix, links, remove, drop_first=False):
    """Each set folder under `parent` turned into bundles in `to`: the bucket's copy of it (the set whose manifest
    names this folder as its source, else <prefix>/<folder>) is fetched, and only when every file in the folder is
    in that set's index (same path and size) and every shard checked out is the loose folder deleted, with any
    junction in `links` that pointed at it (owner, 2026-10-27: yes to G: holding bundles, not loose files; a set
    is pulled from the bucket when needed). A folder with files the bucket lacks, or no complete set, stays.
    The index holds each file's path, size and sha256, but hashing every loose file again would read the whole
    slow disk a second time; so a file changed in place at the same size is caught by its time instead: a folder
    with any file written after its set's first shard went up (less CHANGED_SLACK) stays too.

    drop_first (with remove; owner, 2026-10-27: "force delete the folder" and pull the bundles from the bucket,
    rather than days of a set at a time) deletes every loose folder that passes those same checks first, and only
    then fetches their sets, one long run of big sequential writes into the room the deletes left. Each set is
    written to `to`/.wanted.json before its folder goes, so a run cut short at any point is finished by the next.
    Until a set's bundles land the bucket is its only copy: a shard the bucket holds wrong is found only then
    (the loose copy is gone; the set is reported and stays wanted). A wanted set whose manifest.json in `to` is the
    bucket's was checked as written by the fetch that wrote it and is not fetched again (re-reading 2.4 TB on each
    rerun would cost a day; `verify --local` reads a set back when wanted)."""
    import shutil
    if drop_first and not remove:
        raise ValueError("drop_first deletes the loose folders, so it needs remove")
    s3, bucket = client()
    by_source, complete, first, listed, mans = {}, set(), {}, set(), {}
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket):
        for o in page.get("Contents", []):
            parts = o["Key"].split("/")
            listed.add(o["Key"])
            if len(parts) == 3 and parts[2].startswith("shard-") and parts[2].endswith(".tar"):
                t = o["LastModified"].timestamp()
                first[(parts[0], parts[1])] = min(t, first.get((parts[0], parts[1]), t))
            if len(parts) == 3 and parts[2] == "manifest.json":
                complete.add((parts[0], parts[1]))
                m = mans[(parts[0], parts[1])] = get_json(s3, bucket, o["Key"])
                by_source.setdefault(os.path.normcase(os.path.abspath(m.get("source", ""))), (parts[0], parts[1]))
    wanted_at = os.path.join(to, ".wanted.json")
    wanted = []
    if drop_first and os.path.isfile(wanted_at):
        with open(wanted_at, encoding="utf-8") as f:
            wanted = [tuple(k) for k in json.load(f)]
    names = sorted(d.name for d in os.scandir(parent) if real_dir(d) and not d.name.startswith("."))
    done, kept = 0, []
    for d in names:
        src = os.path.join(parent, d)
        key = by_source.get(os.path.normcase(os.path.abspath(src)))
        key = key or ((prefix, d) if (prefix, d) in complete else None)
        timed = walk(src, times=True)
        files = [(r, n) for r, n, _ in timed]
        if not files:
            print(f"{d}: empty folder, left as it is", flush=True)
            continue
        if key is None:
            print(f"{d}: KEPT, the bucket holds no complete set of it", flush=True)
            kept.append(d)
            continue
        have = {(r["p"], r["n"]) for r in index_of(s3, bucket, f"{key[0]}/{key[1]}")}
        extra = [f for f in files if f not in have]
        if extra:
            print(f"{d}: KEPT, {len(extra):,} of its files ({sum(n for _, n in extra) / 1e9:.2f} GB) are not in "
                  f"{key[0]}/{key[1]}", flush=True)
            kept.append(d)
            continue
        since = first.get(key, 0.0) - CHANGED_SLACK
        changed = [r for r, _, t in timed if t > since]
        if changed:
            print(f"{d}: KEPT, {len(changed):,} of its files were written after {key[0]}/{key[1]} began going up "
                  f"(first: {changed[0]}); push it again with --force before it can go", flush=True)
            kept.append(d)
            continue
        need = sum(n for _, n in files)
        gone = [s["key"] for s in mans[key].get("shards", []) if s["key"] not in listed]
        if gone:                                        # a manifest is written last, so this should never be seen
            print(f"{d}: KEPT, {len(gone)} of {key[0]}/{key[1]}'s shards are not in the bucket (first: {gone[0]})",
                  flush=True)
            kept.append(d)
            continue
        if not drop_first and not os.path.isfile(os.path.join(to, *key, "manifest.json")) and \
                shutil.disk_usage(os.path.splitdrive(os.path.abspath(to))[0] + os.sep).free < need + 20e9:
            print(f"{d}: KEPT, not enough room in {to} for {need / 1e9:.0f} GB", flush=True)
            kept.append(d)
            continue
        rest_owed()                                     # before the lock: a resting disk holds no set
        fd = set_lock(*key)
        if fd is None:
            print(f"{d}: KEPT for now, a run is pushing {key[0]}/{key[1]}", flush=True)
            kept.append(d)
            continue
        try:                                            # held until the loose folder is gone, so no push reads it then
            if drop_first:
                if key not in wanted:
                    wanted.append(key)
                    os.makedirs(to, exist_ok=True)
                    durable(wanted_at, json.dumps(wanted).encode())   # on the disk before the folder goes
            elif not fetch(key[1], key[0], to, s3, bucket):
                kept.append(d)
                continue
            if remove:
                t = time.time()
                target = os.path.normcase(os.path.abspath(src))
                for e in (os.scandir(links) if links and os.path.isdir(links) else []):
                    try:
                        if e.is_junction() and os.path.normcase(os.readlink(e.path).removeprefix("\\\\?\\")) == target:
                            os.rmdir(e.path)            # the link only; what it pointed at is the folder going now
                            print(f"{d}: removed the link {e.path}", flush=True)
                    except OSError:
                        pass
                shutil.rmtree(src)
                print(f"{d}: loose folder deleted ({len(files):,} files, {need / 1e9:.1f} GB, {time.time() - t:.0f} s); "
                      + (f"its bundles come from {key[0]}/{key[1]} next" if drop_first
                         else f"its bundles are in {os.path.join(to, *key)}"), flush=True)
        finally:
            os.close(fd)
        done += 1
    if not drop_first:
        print(f"localize {parent}: {done} sets now bundles in {to}" + (f"; kept: {', '.join(kept)}" if kept else ""),
              flush=True)
        return not kept
    got, missed = 0, []
    print(f"localize {parent}: {done} loose sets deleted; fetching the {len(wanted)} wanted sets into {to}", flush=True)
    for key in wanted:
        try:
            with open(os.path.join(to, *key, "manifest.json"), encoding="utf-8") as f:
                if json.load(f) == mans.get(key):
                    continue                            # whole, and checked as written by the fetch that wrote it
        except (OSError, ValueError):
            pass                                        # none, or not the bucket's: fetch checks every shard again
        rest_owed()
        fd = set_lock(*key)
        if fd is None:
            print(f"{key[0]}/{key[1]}: NOT fetched for now, a run is pushing it", flush=True)
            missed.append(f"{key[0]}/{key[1]}")
            continue
        try:
            if fetch(key[1], key[0], to, s3, bucket):
                got += 1
            else:
                missed.append(f"{key[0]}/{key[1]}")
        finally:
            os.close(fd)
    print(f"localize {parent}: {got} sets fetched as bundles into {to}"
          + (f"; NOT yet, run again: {', '.join(missed)}" if missed else "")
          + (f"; kept as loose folders: {', '.join(kept)}" if kept else ""), flush=True)
    return not kept and not missed


def ls(prefix, local=None):
    s3, bucket = store(local)
    total = 0
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=f"{prefix}/", Delimiter="/"):
        for p in page.get("CommonPrefixes", []):
            base = p["Prefix"].rstrip("/")
            m = head(s3, bucket, f"{base}/manifest.json") and get_json(s3, bucket, f"{base}/manifest.json")
            if m:
                total += m["bytes"]
                print(f"{base:60s} {m['files']:>10,} files {m['bytes'] / 1e9:9.1f} GB  complete {m['made']}")
            else:
                print(f"{base:60s} in progress")
    print(f"complete: {total / 1e12:.2f} TB")


LOGS = os.environ.get("RAIDIOLOGY_CLOUD_LOGS", "E:/rAidiology/logs")
POOLS = {"G": ("G",), "other": ("rest", "ssd")}   # lanes of tmp/cloud_push_all.ps1; rest and ssd share one list


def progress(sizes):
    """One bar for the whole upload. Done: every byte in the bucket now. To send: finished sets as the bucket holds
    them, plus each unfinished set at its source size: the size its lane logged when it started the set
    ("<set>: N files, X GB, K shards"), else the `sizes` file a one-off walk wrote ("sized <lane> <prefix>/<set>: X GB",
    lane G or any other). Time left per pool of lanes: its GB left at the shard GB its lanes logged in the last hour."""
    import datetime as dt
    import re
    s3, bucket = client()
    have, complete, tars = {}, set(), {}
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket):
        for o in page.get("Contents", []):
            parts = o["Key"].split("/")
            if len(parts) >= 3:
                have[(parts[0], parts[1])] = have.get((parts[0], parts[1]), 0) + o["Size"]
                if parts[2] == "manifest.json":
                    complete.add((parts[0], parts[1]))
                if parts[2].startswith("shard-") and parts[2].endswith(".tar"):
                    tars[(parts[0], parts[1])] = tars.get((parts[0], parts[1]), 0) + o["Size"]
    size, pool_of = {}, {}
    if os.path.exists(sizes):
        with open(sizes, encoding="utf-8", errors="replace") as f:
            for line in f:
                m = re.match(r"\s*sized (\S+) ([^/\s]+)/(\S+): ([\d.]+) GB", line)
                if m and float(m[4]) > 0:
                    size[(m[2], m[3])] = float(m[4]) * 1e9
                    pool_of[(m[2], m[3])] = "G" if m[1] == "G" else "other"
    now, pace = dt.datetime.now(), {}
    for pool, lanes in POOLS.items():
        pace[pool] = 0.0
        for lane in lanes:
            log, prefix = os.path.join(LOGS, f"cloud_store.{lane}.log"), None
            if not os.path.exists(log):
                continue
            with open(log, encoding="utf-8", errors="replace") as f:
                for line in f:
                    m = re.match(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) (.*)", line.rstrip())
                    if not m:
                        continue
                    p = re.search(r"== cloud_store push(?:-all)? .*--prefix (\S+)", m[2])
                    prefix = p[1] if p else prefix
                    s = re.match(r"(\S+): [\d,]+ files, ([\d.]+) GB, \d+ shards", m[2])
                    if s and prefix:
                        size[(prefix, s[1])] = float(s[2]) * 1e9
                        pool_of[(prefix, s[1])] = pool
                    u = re.search(r"shard \d+/\d+ up \(([\d.]+) GB", m[2])
                    if u and (now - dt.datetime.strptime(m[1], "%Y-%m-%d %H:%M:%S")).total_seconds() <= 3600:
                        pace[pool] += float(u[1]) * 1e9
    done = sum(have.values())
    left = {pool: 0.0 for pool in POOLS}
    for k, n in size.items():
        if k not in complete:
            left[pool_of[k]] += max(0.0, n - have.get(k, 0))
    total = max(done, sum(n for k, n in have.items() if k in complete)
                + sum(max(n, have.get(k, 0)) for k, n in size.items() if k not in complete))
    width, frac = 30, done / total if total else 0.0
    print(f"[{'█' * round(frac * width)}{'░' * (width - round(frac * width))}] {frac:5.1%}   "
          f"{done / 1e9:,.0f} of {total / 1e9:,.0f} GB up   {(total - done) / 1e9:,.0f} GB left")
    hours = {}
    for pool in POOLS:
        hours[pool] = left[pool] / pace[pool] if pace[pool] else (0.0 if not left[pool] else float("inf"))
        print(f"  {pool + ' lanes':12s} {left[pool] / 1e9:7,.0f} GB left at {pace[pool] / 1e9:4.0f} GB/h (last hour)"
              f" -> {hours[pool]:5.1f} h")
    last = max(hours.values())
    if last < float("inf"):
        print(f"  all done in about {last:.0f} h, around {(now + dt.timedelta(hours=last)).strftime('%a %H:%M')}"
              f"   ({len(complete)} sets finished)")
    repack(tars, complete, size, now)
    return True


BUNDLES = os.environ.get("RAIDIOLOGY_CLOUD_BUNDLES", "G:/rAidiology/bundles")
COLD = os.environ.get("RAIDIOLOGY_CLOUD_COLD", "G:/rAidiology/cold")
# a G: folder that went up under another name (tmp/cloud_push_all.ps1: G:'s archive clashes with H:'s archive set)
ELSEWHERE = {"archive": ("records", "cold-archive-G")}


def repack(tars, complete, size, now):
    """The second bar, G:'s repack (localize): GB held as 1 GB bundles on G: of GB its sets come to (the bucket's
    shards of a finished set, the source size of one still going up), at the bundle GB written in the last hour.
    Reads only G:'s two top folders and the bundle files' sizes and times, never the loose sets."""
    import datetime as dt
    if not os.path.isdir(BUNDLES) and not os.path.isdir(COLD):
        return
    on, recent, cutoff = {}, 0, now.timestamp() - 3600
    for pre in (os.scandir(BUNDLES) if os.path.isdir(BUNDLES) else []):
        for s in (os.scandir(pre.path) if pre.is_dir() else []):
            if s.is_dir():
                for f in os.scandir(s.path):
                    if f.name.endswith(".tar"):
                        st = f.stat()
                        on[(pre.name, s.name)] = on.get((pre.name, s.name), 0) + st.st_size
                        recent += st.st_size if st.st_mtime >= cutoff else 0
    loose = [d.name for d in os.scandir(COLD) if real_dir(d) and not d.name.startswith(".")] if os.path.isdir(COLD) else []
    want = set(on) | {ELSEWHERE.get(n, ("datasets", n)) for n in loose}
    total = sum(max(on.get(k, 0), tars.get(k, 0) if k in complete else size.get(k, tars.get(k, 0))) for k in want)
    done = sum(on.values())
    width, frac = 30, done / total if total else 0.0
    hours = (total - done) / recent if recent else float("inf")
    print(f"[{'█' * round(frac * width)}{'░' * (width - round(frac * width))}] {frac:5.1%}   "
          f"{done / 1e9:,.0f} of {total / 1e9:,.0f} GB repacked on G: as 1 GB bundles   {len(loose)} loose sets left")
    print(f"  G: repack     {(total - done) / 1e9:7,.0f} GB left at {recent / 1e9:4.0f} GB/h (last hour)"
          + (f" -> {hours:5.1f} h, around {(now + dt.timedelta(hours=hours)).strftime('%a %b %d %H:%M')}" if recent else ""))


PRICE_TB_MONTH = 6.95          # B2 pay-as-you-go storage, $/TB per 30 days (backblaze.com pricing page, 2026-10)
FREE_BYTES = 10e9              # the first 10 GB stored are free
FREE_EGRESS = 3                # downloads are free up to 3x the average stored
CREDIT = (10_000.00, "2026-10-26")   # the Flamethrower credit, seen as a ($10,000.00) adjustment on billing_card.htm


def held(s3, bucket):
    """(uploaded at, bytes) for everything the bucket bills now: each file version, and each unfinished large
    file's parts (billed like files) from when that upload began. The parts' sizes need writeFiles; a key without
    it counts the upload with size None."""
    out = []
    for page in s3.get_paginator("list_object_versions").paginate(Bucket=bucket):
        out += [(v["LastModified"].timestamp(), v["Size"]) for v in page.get("Versions", [])]
    for page in s3.get_paginator("list_multipart_uploads").paginate(Bucket=bucket):
        for u in page.get("Uploads", []):
            try:
                n = sum(p["Size"] for p in s3.list_parts(Bucket=bucket, Key=u["Key"], UploadId=u["UploadId"])
                        .get("Parts", []))
            except s3.exceptions.ClientError:
                n = None
            out.append((u["Initiated"].timestamp(), n))
    return out


def usage(since_day):
    """The whole Backblaze account from the API alone, nothing recorded between runs: what every bucket stores,
    what that costs a month, what was uploaded, and the storage cost since `since_day` (default: the day the
    credit landed), rebuilt from when each byte still held was uploaded. No API returns the credit balance or the
    bill (probed 2026-10-26: 55 likely call names on v1-v3 and both hosts, the official SDK and the docs; only the
    billing page shows them), so this is the estimate to check that page against. It cannot see bytes since
    deleted (so it reads a little low) nor downloads and API calls, which no API reports either: downloads are
    free up to 3x what is stored and our calls stay inside the daily free allowance."""
    import boto3
    e = env()
    region = e["RAID_B2_S3"].split("//")[1].split(".")[1]
    s3 = boto3.client("s3", endpoint_url=e["RAID_B2_S3"], region_name=region,
                      aws_access_key_id=e["RAID_B2_MON_KEY_ID"], aws_secret_access_key=e["RAID_B2_MON_APP_KEY"])
    now, since = time.time(), time.mktime(time.strptime(since_day, "%Y-%m-%d"))
    events, rows = [], []
    for b in s3.list_buckets()["Buckets"]:
        h = held(s3, b["Name"])
        events += [(t, n or 0) for t, n in h]
        rows.append((b["Name"], len(h), sum(n or 0 for _, n in h), sum(n is None for _, n in h)))
    total = sum(r[2] for r in rows)
    # bytes held as a step in time, billed above the free 10 GB, added up from `since` to now
    events.sort()
    level = cost = 0.0
    at = since
    for t, n in events:
        if t > since:
            cost += max(0.0, level - FREE_BYTES) * (t - at)
            at = t
        level += n
    cost += max(0.0, level - FREE_BYTES) * (now - at)
    cost = cost / 1e12 / (30 * 86400) * PRICE_TB_MONTH
    month = max(0.0, total - FREE_BYTES) / 1e12 * PRICE_TB_MONTH
    up = sum(n for t, n in events if t > since)
    print(f"Backblaze account (accounts@connections.icu), {time.strftime('%Y-%m-%d %H:%M')}")
    for name, files, n, unknown in sorted(rows, key=lambda r: -r[2]):
        if files:
            print(f"  {name:40s} {files:>9,} files {n / 1e9:9.1f} GB"
                  + (f"  (+{unknown} unfinished uploads of unknown size)" if unknown else ""))
    print(f"  stored now     {total / 1e12:.3f} TB -> ${month:,.2f}/month (${month * 12:,.0f}/year)")
    print(f"  uploaded since {since_day}: {up / 1e9:,.1f} GB (uploads are free)")
    print(f"  downloads      free up to about {FREE_EGRESS * total / 1e12:.1f} TB/month at this size (no API reports them)")
    print(f"  storage cost since {since_day}: about ${cost:,.2f}")
    if since_day == CREDIT[1]:
        left = CREDIT[0] - cost
        print(f"  credit         ${CREDIT[0]:,.0f} added {CREDIT[1]}: about ${left:,.2f} left"
              + (f", about {left / month / 12:,.1f} years at this size" if month else ""))
    print("  exact figures: Backblaze billing page (account menu > Billing)")
    return True


def selftest():
    """Packing, offsets and the shard cut, on a made-up folder, with no bucket: every file read back by its offset."""
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "set")
        sizes = {"a/1.dcm": 0, "a/2.dcm": 700, "b/1.dcm": 513, "b/c/2.dcm": 4096, "d/1.dcm": 100_000,
                 "d/2.dcm": 1, "e/big.dcm": SMALL + 1, "long/" + "x" * 150 + "/f.dcm": 2000}
        for rel, n in sizes.items():
            os.makedirs(os.path.dirname(os.path.join(src, rel)), exist_ok=True)
            with open(os.path.join(src, rel), "wb") as f:
                f.write(os.urandom(n))
        files = walk(src)
        assert [r for r, _ in files] == sorted(sizes), files
        shards = plan(files, 1000)
        assert all(len({r.rpartition("/")[0] for r, _ in s[:-1]}) <= 1 or sum(n for _, n in s) < 2000 for s in shards)
        assert sum(len(s) for s in shards) == len(sizes)
        assert shards[0][0][0] == "a/1.dcm" and len(shards) > 1, shards
        seen = 0
        for i, part in enumerate(shards):
            out = os.path.join(tmp, f"s{i}.tar")
            sha, rows = pack(src, part, out)
            with open(out, "rb") as f:
                blob = f.read()
            assert hashlib.sha256(blob).hexdigest() == sha
            for r in rows:
                with open(os.path.join(src, r["p"]), "rb") as f:
                    want = f.read()
                assert blob[r["o"]:r["o"] + r["n"]] == want, r["p"]
                assert hashlib.sha256(want).hexdigest() == r["h"]
                seen += 1
            with tarfile.open(out) as tf:
                assert [m.name for m in tf] == [r for r, _ in part]
        # a published zip kept whole: the ranges pull-urls asks for never reach a member left out, and every member
        # kept comes back out of them byte for byte
        zpath = os.path.join(tmp, "pub.zip")
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
            for scan in ("s0001", "s0002", "s0003", "s0004"):
                for f in ("segmentations/a.nii.gz", "segmentations/b.nii.gz", "ct.nii.gz"):
                    zf.writestr(f"top/{scan}/{f}", os.urandom(3000) if f == "ct.nii.gz" else b"\0" * 5000 + os.urandom(9))
            zf.writestr("top/meta.csv", b"image_id\n")
        with zipfile.ZipFile(zpath) as zf:
            rows = zip_rows(zf.infolist(), zf.start_dir)
            want = {r["p"]: zf.read(r["p"]) for r in rows}
        with open(zpath, "rb") as f:
            blob = f.read()
        left = [r for r in rows if "/s0002/" in r["p"]]
        runs = zip_runs([r for r in rows if "/s0002/" not in r["p"]])
        assert [len(x) for x in runs] == [3, 7], [len(x) for x in runs]
        assert len(zip_runs([r for r in rows if "/s0002/" not in r["p"]], limit=4000)) > 2
        out, zipped = os.path.join(tmp, "zipout"), 0
        for run in runs:
            lo, hi = run_range(run)
            for x in left:                 # not one byte of a member left out, its header included
                assert hi <= x["o"] or lo >= x["e"], (run[0]["p"], x["p"])
            wrote, _, bad = take(blob[lo:hi], lo, run, out)
            assert wrote == len(run) and not bad, (wrote, bad)
            zipped += wrote
        for r in rows:
            dest = inside(out, r["p"])
            if "/s0002/" in r["p"]:
                assert not os.path.exists(dest), r["p"]
            else:
                with open(dest, "rb") as f:
                    assert f.read() == want[r["p"]], r["p"]
        bad_row = dict(runs[0][0], crc="00000000")
        assert take(blob, 0, [bad_row], os.path.join(tmp, "zipbad"))[2] == [bad_row["p"]]
        try:
            take(blob[:runs[0][-1]["e"] - 1], 0, runs[0], os.path.join(tmp, "zipcut"))
            raise AssertionError("a range cut short was read")
        except OSError:
            pass
        relayed = _relay_selftest(tmp)
    print(f"selftest ok: {seen} files in {len(shards)} shards, every byte range and sha256 matches; "
          f"{zipped} zip members read back by range, none of the {len(left)} left out reached; {relayed} parts relayed "
          f"to a pretend bucket, md5 right, a rerun sent none, a wrong md5 said so")
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("push", "push-all"):
        p = sub.add_parser(c)
        p.add_argument("folder")
        p.add_argument("--name")
        p.add_argument("--prefix", default="datasets")
        p.add_argument("--shard-gb", type=float, default=1.0)
        p.add_argument("--uploads", type=int, default=2)
        p.add_argument("--skip", default="")
        p.add_argument("--only", default="")
        p.add_argument("--force", action="store_true")
    p = sub.add_parser("pull")
    p.add_argument("set")
    p.add_argument("--to", required=True)
    p.add_argument("--prefix", default="datasets")
    p.add_argument("--match")
    p.add_argument("--local")
    p = sub.add_parser("presign")
    p.add_argument("set")
    p.add_argument("--match", action="append", default=[], help="a glob of index paths; repeatable; none = all")
    p.add_argument("--prefix", default="datasets")
    p.add_argument("--exclude-from", help="a file of globs to leave out, one per line")
    p.add_argument("--hours", type=float, default=6.0)
    p.add_argument("--out", required=True)
    p = sub.add_parser("pull-urls")
    p.add_argument("plan")
    p.add_argument("--to", required=True)
    p.add_argument("--jobs", type=int, default=8)
    p = sub.add_parser("mirror-plan")
    p.add_argument("url")
    p.add_argument("--name", required=True)
    p.add_argument("--md5", required=True, help="the archive's md5 as its publisher lists it")
    p.add_argument("--prefix", default="datasets")
    p.add_argument("--hours", type=float, default=12.0)
    p.add_argument("--out", required=True)
    p = sub.add_parser("relay")
    p.add_argument("plan")
    p.add_argument("--out", required=True)
    p.add_argument("--jobs", type=int, default=16, help="parts read and sent at once (each holds 64 MB)")
    p = sub.add_parser("mirror-finish")
    p.add_argument("plan")
    p.add_argument("result")
    p = sub.add_parser("cat")
    p.add_argument("set")
    p.add_argument("path")
    p.add_argument("--out")
    p.add_argument("--prefix", default="datasets")
    p.add_argument("--local")
    p = sub.add_parser("ls")
    p.add_argument("--prefix", default="datasets")
    p.add_argument("--local")
    p = sub.add_parser("verify")
    p.add_argument("set")
    p.add_argument("--prefix", default="datasets")
    p.add_argument("--sample", type=int, default=50)
    p.add_argument("--local")
    p = sub.add_parser("fetch")
    p.add_argument("set")
    p.add_argument("--to", required=True)
    p.add_argument("--prefix", default="datasets")
    p = sub.add_parser("localize")
    p.add_argument("parent")
    p.add_argument("--to", required=True)
    p.add_argument("--prefix", default="datasets")
    p.add_argument("--links", help="a folder whose junctions into parent are removed with the loose sets")
    p.add_argument("--remove", action="store_true", help="delete each loose set once its bundles check out")
    p.add_argument("--drop-first", action="store_true",
                   help="with --remove: delete every covered loose set first, then fetch all their bundles")
    sub.add_parser("selftest")
    p = sub.add_parser("usage")
    p.add_argument("--since", default=CREDIT[1], help="add up storage cost from this day (YYYY-MM-DD)")
    p = sub.add_parser("progress")
    p.add_argument("--sizes", default=os.path.join(LOGS, "cloud_sizes.txt"))
    a = ap.parse_args()
    if a.cmd == "push":
        ok = push(a.folder, a.name or os.path.basename(os.path.normpath(a.folder)), a.prefix, a.shard_gb, a.uploads,
                  a.force)
    elif a.cmd == "push-all":
        names = lambda s: {x for x in s.split(",") if x}
        ok = push_all(a.folder, a.prefix, a.shard_gb, a.uploads, names(a.skip), names(a.only), a.force)
    elif a.cmd == "pull":
        ok = pull(a.set, a.to, a.prefix, a.match, a.local)
    elif a.cmd == "presign":
        skip = [x.strip() for x in open(a.exclude_from, encoding="utf-8")] if a.exclude_from else []
        ok = presign(a.set, a.prefix, a.match, [x for x in skip if x], a.hours, a.out)
    elif a.cmd == "pull-urls":
        ok = pull_urls(a.plan, a.to, a.jobs)
    elif a.cmd == "mirror-plan":
        ok = mirror_plan(a.url, a.name, a.prefix, a.md5, a.hours, a.out)
    elif a.cmd == "relay":
        ok = relay(a.plan, a.jobs, a.out)
    elif a.cmd == "mirror-finish":
        ok = mirror_finish(a.plan, a.result)
    elif a.cmd == "cat":
        ok = cat(a.set, a.path, a.out, a.prefix, a.local)
    elif a.cmd == "verify":
        ok = verify(a.set, a.prefix, a.sample, a.local)
    elif a.cmd == "selftest":
        ok = selftest()
    elif a.cmd == "usage":
        ok = usage(a.since)
    elif a.cmd == "fetch":
        ok = fetch(a.set, a.prefix, a.to)
    elif a.cmd == "localize":
        ok = localize(a.parent, a.to, a.prefix, a.links, a.remove, a.drop_first)
    elif a.cmd == "progress":
        ok = progress(a.sizes)
    else:
        ls(a.prefix, a.local)
        ok = True
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

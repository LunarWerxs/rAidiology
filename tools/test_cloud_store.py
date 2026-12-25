"""Tests for cloud_store's push, resend and localize. Each runs against an in-memory bucket, never Backblaze.

Why. push decides when a set is COMPLETE in the bucket, and localize deletes a set's loose folder once its bundles
are on disk: a wrong answer from either loses data without a sound. So the paths that went wrong, or could, run here:

- push, a file that cannot be read: the set completes without it and its manifest lists it; a rerun once it reads
  takes it; too many bad files, a source file changing size mid-pack, or the disk vanishing stop the set cleanly
  (no manifest, nothing staged, no uploader left); a set another run holds is left to it; an empty folder marks
  nothing complete; the same set name from another disk is checked file by file.
- push, an upload that drops (2026-10-27: omama-db-2d-1024 failed at 47/50 shards when one ConnectionClosedError
  outlasted botocore's retries): sent again and the set completes; a shard that never goes up stops the set after
  SEND_TRIES sends with nothing staged; the rerun resumes by shard.
- localize: a covered set becomes bundles and its loose folder and the junction to it go; a folder with a file the
  bucket lacks, one never pushed, an empty one and one whose shard comes down wrong all stay; pull, cat, verify and
  ls read the bundles as they read the bucket; a rerun keeps what is done.
- localize, what a review found 2026-10-27: a file rewritten in place at the same size after the push keeps its
  folder; a manifest.json already on disk is not trusted (a damaged bundle is fetched again); a shard that does not
  check out as written to the bundles disk keeps the loose folder.

    python tools/test_cloud_store.py
"""
import builtins
import contextlib
import datetime
import gzip
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools import cloud_store as cs

SMALL_SHARD = 1000 / (1 << 30)          # 1000 bytes: the 700-900 byte files below go one or two to a shard


class ClientError(Exception):
    def __init__(self):
        self.response = {"Error": {"Code": "404"}}


class Dropped(Exception):
    pass


class Fake:
    """The calls cloud_store makes, on a dict. `fail[key] = n` drops the next n uploads of that key, `dfail[key] = n`
    the next n downloads."""
    exceptions = type("E", (), {"ClientError": ClientError})

    def __init__(self):
        self.o, self.t, self.fail, self.sends, self.dfail = {}, {}, {}, {}, {}

    def head_object(self, Bucket, Key):
        if Key not in self.o:
            raise ClientError()
        b, m = self.o[Key]
        return {"ContentLength": len(b), "Metadata": m}

    def put_object(self, Bucket, Key, Body):
        self.o[Key], self.t[Key] = (Body, {}), datetime.datetime.now(datetime.UTC)

    def upload_file(self, f, Bucket, Key, ExtraArgs, Config):
        self.sends[Key] = self.sends.get(Key, 0) + 1
        if self.fail.get(Key, 0) > 0:
            self.fail[Key] -= 1
            raise Dropped("Connection was closed before we received a valid response")
        with open(f, "rb") as fh:
            self.o[Key], self.t[Key] = (fh.read(), ExtraArgs["Metadata"]), datetime.datetime.now(datetime.UTC)

    def download_file(self, Bucket, Key, Filename, Config):
        if self.dfail.get(Key, 0) > 0:
            self.dfail[Key] -= 1
            with open(Filename, "wb") as f:
                f.write(b"half a shard")
            raise Dropped("SSL: UNEXPECTED_EOF_WHILE_READING")
        with open(Filename, "wb") as f:
            f.write(self.o[Key][0])

    def get_object(self, Bucket, Key, Range=None):
        b = self.o[Key][0]
        if Range:
            a, z = (int(x) for x in Range.removeprefix("bytes=").split("-"))
            b = b[a:z + 1]
        return {"Body": io.BytesIO(b)}

    def get_paginator(self, op):
        o = self.o

        t = self.t

        class P:
            def paginate(self, Bucket, Prefix="", **k):
                if op == "list_multipart_uploads":
                    return [{"Uploads": []}]
                return [{"Contents": [{"Key": key, "Size": len(v[0]), "LastModified": t[key]}
                                      for key, v in sorted(o.items()) if key.startswith(Prefix)]}]
        return P()


def bucket(tmp):
    """A fresh in-memory bucket and staging folder for one group of tests."""
    fake = Fake()
    cs.client = lambda: (fake, "b")
    cs.transfer = lambda u: None
    cs.STAGE = os.path.join(tmp, "stage")
    return fake


def staged():
    return [x for x in os.listdir(cs.STAGE) if x.endswith(".tar")] if os.path.isdir(cs.STAGE) else []


def write(root, rels, size=700, age=2 * 86400):
    """Files of random bytes, dated `age` seconds ago (a cold set's files are old)."""
    for rel in rels:
        p = os.path.join(root, *rel.split("/"))
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as f:
            f.write(os.urandom(size))
        old = time.time() - age
        os.utime(p, (old, old))


def test_unreadable(tmp):
    fake = bucket(tmp)
    src = os.path.join(tmp, "set")
    write(src, ["a/1", "a/2", "b/1", "b/2", "c/1"])
    bad = {os.path.join(src, "b/1")}
    real_open = builtins.open

    def flaky(p, *a, **k):
        if p in bad:
            raise OSError(22, "Invalid argument")
        return real_open(p, *a, **k)
    cs.open = flaky
    try:
        assert cs.push(src, "s", "t", SMALL_SHARD, 2) is True
        m = json.loads(fake.o["t/s/manifest.json"][0])
        assert m["unreadable"] == ["b/1"] and m["files"] == 4, m
        idx = [json.loads(r) for r in gzip.decompress(fake.o["t/s/index.jsonl.gz"][0]).decode().splitlines()]
        assert sorted(r["p"] for r in idx) == ["a/1", "a/2", "b/2", "c/1"], idx
        assert not staged()
        print("1 ok: an unreadable file is left out and listed in the manifest, nothing left staged")

        bad.clear()
        assert cs.push(src, "s", "t", SMALL_SHARD, 2, force=True) is True
        m = json.loads(fake.o["t/s/manifest.json"][0])
        assert m["unreadable"] == [] and m["files"] == 5, m
        print("2 ok: the rerun packs that shard again and takes the file")

        keep, cs.MAX_UNREADABLE = cs.MAX_UNREADABLE, 1
        try:
            bad |= {os.path.join(src, "a/1"), os.path.join(src, "c/1")}
            assert cs.push(src, "s2", "t", SMALL_SHARD, 2) is False
            assert "t/s2/manifest.json" not in fake.o and not staged()
        finally:
            cs.MAX_UNREADABLE = keep
        bad.clear()
        print("3 ok: too many unreadable files stop the set cleanly")
    finally:
        cs.open = real_open

    parent = os.path.join(tmp, "parent")
    for n in ["x", "y", "z"]:
        write(os.path.join(parent, n), ["f"], 1)
    real_push = cs.push

    def push_then_vanish(s, n, *a, **k):
        ok = real_push(s, n, *a, **k)
        shutil.rmtree(parent)
        return ok
    cs.push = push_then_vanish
    try:
        assert cs.push_all(parent, "t", 1.0, 2, set(), set()) is False
    finally:
        cs.push = real_push
    print("4 ok: push_all stops when the disk goes")

    forced = []
    real_push = cs.push
    cs.push = lambda s, n, *a: (forced.append(a[-1]), True)[1]
    try:
        write(os.path.join(parent, "only"), ["f"], 1)
        assert cs.push_all(parent, "t", 1.0, 2, set(), set(), force=True) is True
    finally:
        cs.push = real_push
    assert forced == [True], forced
    print("5 ok: push-all passes --force on to each set")

    held = cs.set_lock("t", "s3")
    assert held is not None
    write(os.path.join(tmp, "s3src"), ["f"], 1)
    assert cs.push(os.path.join(tmp, "s3src"), "s3", "t", 1.0, 2) is False and "t/s3/manifest.json" not in fake.o
    os.close(held)
    assert cs.push(os.path.join(tmp, "s3src"), "s3", "t", 1.0, 2) is True
    print("5 ok: a set another run holds is left to it, then pushed once free")

    before = threading.active_count()
    real_walk = cs.walk
    cs.walk = lambda top: [(r, n + 1 if r == "b/2" else n) for r, n in real_walk(top)]
    try:
        assert cs.push(src, "s6", "t", SMALL_SHARD, 2) is False and "t/s6/manifest.json" not in fake.o
    finally:
        cs.walk = real_walk
    assert not staged() and threading.active_count() == before, (threading.active_count(), before)
    print("6 ok: a file changing size mid-pack stops the set, nothing staged, uploaders ended")

    empty = os.path.join(tmp, "empty", "s7")
    os.makedirs(empty)
    assert cs.push(empty, "s7", "t", 1.0, 2) is True and "t/s7/manifest.json" not in fake.o
    fake.o["t/s7/manifest.json"] = (json.dumps({"files": 0, "source": empty}).encode(), {})
    full = os.path.join(tmp, "full", "s7")
    write(full, ["f"], 2)
    assert cs.push(full, "s7", "t", 1.0, 2) is True and json.loads(fake.o["t/s7/manifest.json"][0])["files"] == 1
    print("7 ok: an empty folder marks nothing complete, and an old 0-file manifest does not block the real set")

    other = os.path.join(tmp, "other", "s7")
    os.makedirs(other)
    shutil.copy(os.path.join(full, "f"), os.path.join(other, "f"))
    assert cs.push(other, "s7", "t", 1.0, 2) is True
    write(other, ["g"], 1)
    assert cs.push(other, "s7", "t", 1.0, 2) is False
    assert json.loads(fake.o["t/s7/manifest.json"][0])["source"] == os.path.abspath(full)
    print("8 ok: a same-named folder on another disk is checked file by file, never skipped blind")


def test_resend(tmp):
    fake = bucket(tmp)
    keep, cs.SEND_WAIT = cs.SEND_WAIT, 0
    try:
        src = os.path.join(tmp, "set")
        write(src, ["a/1", "a/2", "b/1", "b/2", "c/1"])
        before = threading.active_count()
        fake.fail["t/s/shard-00002.tar"] = 1
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            assert cs.push(src, "s", "t", SMALL_SHARD, 2) is True, out.getvalue()
        log = out.getvalue()
        assert "shard 3/3 failed (Dropped(" in log and "sending it again in 0 s (try 2 of 3)" in log, log
        assert "s: COMPLETE" in log and fake.sends["t/s/shard-00002.tar"] == 2, (log, fake.sends)
        assert json.loads(fake.o["t/s/manifest.json"][0])["files"] == 5
        assert not staged() and threading.active_count() == before
        print("9 ok: a dropped upload is sent again and the set completes")

        fake.fail["t/s10/shard-00001.tar"] = 99
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            assert cs.push(src, "s10", "t", SMALL_SHARD, 2) is False
        log = out.getvalue()
        assert fake.sends["t/s10/shard-00001.tar"] == cs.SEND_TRIES == 3, fake.sends
        assert "s10: NOT complete" in log and "(sent 3 times)" in log, log
        assert "t/s10/manifest.json" not in fake.o
        assert not staged() and threading.active_count() == before, (staged(), threading.active_count(), before)
        print("10 ok: a shard that never goes up stops the set after 3 sends, nothing staged, no manifest")

        fake.fail.clear()
        sends = dict(fake.sends)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            assert cs.push(src, "s10", "t", SMALL_SHARD, 2) is True
        log = out.getvalue()
        assert "already up" in log and "s10: COMPLETE" in log, log
        resent = [k for k in fake.sends if k.startswith("t/s10/") and fake.sends[k] != sends.get(k, 0)]
        assert "t/s10/shard-00001.tar" in resent and "t/s10/shard-00000.tar" not in resent, resent
        assert json.loads(fake.o["t/s10/manifest.json"][0])["files"] == 5
        print("11 ok: the rerun resumes by shard and completes the set")
    finally:
        cs.SEND_WAIT = keep


def test_localize(tmp):
    fake = bucket(tmp)
    parent, to, links = (os.path.join(tmp, x) for x in ("cold", "bundles", "links"))
    os.makedirs(links)
    orig = {}
    for s, rels in {"s1": ["a/1", "a/2", "b/1"], "s2": ["x/1", "x/2"], "s4": ["q/1"], "s5": ["z/1", "z/2"]}.items():
        write(os.path.join(parent, s), rels, 900)
        for rel in rels:
            with open(os.path.join(parent, s, *rel.split("/")), "rb") as f:
                orig[(s, rel)] = f.read()
    os.makedirs(os.path.join(parent, "s3"))
    for s in ("s1", "s2", "s5"):
        assert cs.push(os.path.join(parent, s), s, "t", SMALL_SHARD, 2) is True
    with open(os.path.join(parent, "s2", "x", "new"), "wb") as f:
        f.write(b"added after the push")
    k5 = next(k for k in fake.o if k.startswith("t/s5/shard-") and k.endswith(".tar"))
    fake.o[k5] = (b"\0" + fake.o[k5][0][1:], fake.o[k5][1])        # s5's first shard now comes down wrong
    subprocess.run(["cmd", "/c", "mklink", "/J", os.path.join(links, "s1"), os.path.join(parent, "s1")],
                   check=True, capture_output=True)
    assert os.path.isdir(os.path.join(links, "s1"))

    assert cs.localize(parent, to, "t", links, remove=True) is False
    assert not os.path.exists(os.path.join(parent, "s1")) and not os.path.lexists(os.path.join(links, "s1"))
    assert os.path.isfile(os.path.join(to, "t", "s1", "manifest.json"))
    for s in ("s2", "s4", "s5"):
        assert os.path.isdir(os.path.join(parent, s)), s
    assert os.path.isdir(os.path.join(parent, "s3")) and not os.path.exists(os.path.join(to, "t", "s5", "manifest.json"))
    assert not [x for x in os.listdir(cs.STAGE) if x.startswith("fetch--")], os.listdir(cs.STAGE)
    print("12 ok: a covered set is bundled, its loose copy and link removed; uncovered, unpushed, bad-shard and "
          "empty sets kept")

    out = os.path.join(tmp, "one")
    assert cs.cat("s1", "a/2", out, "t", local=to)
    with open(out, "rb") as f:
        assert f.read() == orig[("s1", "a/2")]
    back = os.path.join(tmp, "back")
    assert cs.pull("s1", back, "t", None, local=to)
    for rel in ["a/1", "a/2", "b/1"]:
        with open(os.path.join(back, *rel.split("/")), "rb") as f:
            assert f.read() == orig[("s1", rel)], rel
    assert cs.verify("s1", "t", 50, local=to)
    cs.ls("t", local=to)
    print("13 ok: cat, pull, verify and ls read the local bundles")

    assert cs.fetch("s1", "t", to) is True
    assert cs.localize(parent, to, "t", links, remove=True) is False and os.path.isdir(os.path.join(parent, "s2"))
    print("14 ok: a rerun skips finished bundles and keeps the uncovered sets")

    # 15. a file rewritten in place at the same size after its set went up: same path and size as the index, so
    # only its time tells; the folder stays
    write(os.path.join(parent, "s6"), ["m/1", "m/2"], 800)
    assert cs.push(os.path.join(parent, "s6"), "s6", "t", SMALL_SHARD, 2) is True
    write(os.path.join(parent, "s6"), ["m/2"], 800, age=0)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        assert cs.localize(parent, to, "t", links, remove=True) is False
    assert "s6: KEPT, 1 of its files were written after t/s6 began going up (first: m/2)" in out.getvalue(), out.getvalue()
    assert os.path.isfile(os.path.join(parent, "s6", "m", "2")) and not os.path.exists(os.path.join(to, "t", "s6"))
    print("15 ok: a file changed in place after the push keeps its folder")

    # 16. a bundle damaged on disk after a whole copy (manifest.json there): the next fetch finds it and fetches it again
    s1 = json.loads(fake.o["t/s1/manifest.json"][0])["shards"][0]
    final = os.path.join(to, "t", "s1", s1["key"].rpartition("/")[2])
    with open(final, "r+b") as f:
        f.write(b"\xff")
    assert cs.sha_of(final) != s1["sha256"]
    assert cs.fetch("s1", "t", to) is True and cs.sha_of(final) == s1["sha256"]
    print("16 ok: a manifest on disk is not trusted; a damaged bundle is found and fetched again")

    # 17. a shard that comes out wrong as written to the bundles disk: the set is not copied and its loose folder stays
    write(os.path.join(parent, "s7"), ["k/1"], 800)
    assert cs.push(os.path.join(parent, "s7"), "s7", "t", SMALL_SHARD, 2) is True
    real_copy = shutil.copyfile

    def bad_copy(a, b, **k):
        real_copy(a, b, **k)
        with open(b, "r+b") as f:
            f.write(b"\xff")
    shutil.copyfile = bad_copy
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            assert cs.localize(parent, to, "t", links, remove=True) is False
    finally:
        shutil.copyfile = real_copy
    assert "s7: NOT copied, t/s7/shard-00000.tar did not check out as written to" in out.getvalue(), out.getvalue()
    assert os.path.isfile(os.path.join(parent, "s7", "k", "1"))
    assert not os.path.exists(os.path.join(to, "t", "s7", "manifest.json"))
    assert not [x for x in os.listdir(os.path.join(to, "t", "s7")) if x.endswith(".part")]
    assert not [x for x in os.listdir(cs.STAGE) if x.startswith("fetch--")], os.listdir(cs.STAGE)
    print("17 ok: a shard that does not check out as written keeps the loose folder, no manifest, no .part and "
          "nothing staged left")

    # 18. a bundles disk that takes shards slowly is rested, longer while it stays slow (capped), and not once it is fast
    write(os.path.join(parent, "s8"), [f"r/{n}" for n in range(16)], 900)
    assert cs.push(os.path.join(parent, "s8"), "s8", "t", SMALL_SHARD, 2) is True
    n8 = len(json.loads(fake.o["t/s8/manifest.json"][0])["shards"])
    assert n8 >= 3, n8
    rests, keep = [], (cs.SLOW_WRITE, cs.PACE_MIN, cs.REST, cs.time.sleep)
    cs.PACE_MIN, cs.REST, cs.time.sleep, cs._slow[0], cs._owed[0] = 0, (60, 150), rests.append, 0, 0
    try:
        cs.SLOW_WRITE = float("inf")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            assert cs.fetch("s8", "t", to) is True
        # every shard but the last rests inside the set; the last one's rest is owed, not slept with the set open
        assert rests == ([60, 120] + [150] * n8)[:n8 - 1] and cs._owed[0] == 150, (rests, cs._owed)
        assert os.path.isfile(os.path.join(to, "t", "s8", "manifest.json"))
        assert "resting it 1 min so its write cache can drain" in out.getvalue(), out.getvalue()
        assert "it rests 2 min before the next set" in out.getvalue(), out.getvalue()
        shutil.rmtree(os.path.join(to, "t", "s8"))
        rests.clear()
        cs.SLOW_WRITE = 0
        assert cs.fetch("s8", "t", to) is True               # takes the owed rest first, then none: the disk is fast
        assert rests == [150] and cs._slow[0] == 0 and cs._owed[0] == 0, (rests, cs._slow, cs._owed)
    finally:
        cs.SLOW_WRITE, cs.PACE_MIN, cs.REST, cs.time.sleep = keep
    print("18 ok: a slow bundles disk is rested (doubling, capped), a set's last rest is owed to the next, "
          "a fast disk is not rested")

    # 19. drop_first: every covered loose folder (and its link) goes first, its set written to .wanted.json before
    # it does, then the wanted sets are fetched; an uncovered folder stays; a set whose bundles did not land stays
    # wanted, and the next run fetches it alone
    parent2 = os.path.join(tmp, "cold2")
    write(os.path.join(parent2, "d1"), ["a/1", "a/2", "b/1"], 900)
    write(os.path.join(parent2, "d2"), ["c/1"], 900)
    write(os.path.join(parent2, "d3"), ["e/1"], 900)                  # never pushed
    with open(os.path.join(parent2, "d2", "c", "1"), "rb") as f:
        d2c1 = f.read()
    for s in ("d1", "d2"):
        assert cs.push(os.path.join(parent2, s), s, "t", SMALL_SHARD, 2) is True
    subprocess.run(["cmd", "/c", "mklink", "/J", os.path.join(links, "d1"), os.path.join(parent2, "d1")],
                   check=True, capture_output=True)
    kd2 = next(k for k in fake.o if k.startswith("t/d2/shard-") and k.endswith(".tar"))
    good = fake.o[kd2]
    fake.o[kd2] = (b"\0" + good[0][1:], good[1])                      # the bucket holds d2's shard wrong
    order, real_rmtree, real_fetch = [], shutil.rmtree, cs.fetch

    def rec_rmtree(p, *a, **k):
        order.append(("rm", os.path.basename(p)))
        return real_rmtree(p, *a, **k)

    def rec_fetch(name, *a, **k):
        order.append(("fetch", name))
        return real_fetch(name, *a, **k)
    shutil.rmtree, cs.fetch = rec_rmtree, rec_fetch
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            assert cs.localize(parent2, to, "t", links, remove=True, drop_first=True) is False
    finally:
        shutil.rmtree, cs.fetch = real_rmtree, real_fetch
    assert order == [("rm", "d1"), ("rm", "d2"), ("fetch", "d1"), ("fetch", "d2")], order
    assert not os.path.exists(os.path.join(parent2, "d1")) and not os.path.lexists(os.path.join(links, "d1"))
    assert not os.path.exists(os.path.join(parent2, "d2")) and os.path.isfile(os.path.join(parent2, "d3", "e", "1"))
    with open(os.path.join(to, ".wanted.json"), encoding="utf-8") as f:
        assert json.load(f) == [["t", "d1"], ["t", "d2"]]
    assert os.path.isfile(os.path.join(to, "t", "d1", "manifest.json"))
    assert not os.path.exists(os.path.join(to, "t", "d2", "manifest.json"))
    assert "NOT yet, run again: t/d2" in out.getvalue() and "kept as loose folders: d3" in out.getvalue(), out.getvalue()
    assert not [x for x in os.listdir(cs.STAGE) if x.startswith("fetch--")], os.listdir(cs.STAGE)
    fake.o[kd2] = good                                                # right again: the rerun fetches d2 alone
    order.clear()
    cs.fetch = rec_fetch
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            assert cs.localize(parent2, to, "t", links, remove=True, drop_first=True) is False   # d3 still loose
    finally:
        cs.fetch = real_fetch
    assert order == [("fetch", "d2")] and "1 sets fetched as bundles" in out.getvalue(), (order, out.getvalue())
    back = os.path.join(tmp, "d2c1")
    assert cs.cat("d2", "c/1", back, "t", local=to)
    with open(back, "rb") as f:
        assert f.read() == d2c1
    assert not [x for x in os.listdir(os.path.join(to, "t", "d2")) if x.endswith(".tmp")]
    with open(os.path.join(to, "t", "d1", "manifest.json"), "wb") as f:
        f.write(b'{"set": "d1", "sha')                              # torn, as a power cut mid-write would leave it
    order.clear()
    cs.fetch = rec_fetch
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            assert cs.localize(parent2, to, "t", links, remove=True, drop_first=True) is False
    finally:
        cs.fetch = real_fetch
    with open(os.path.join(to, "t", "d1", "manifest.json"), "rb") as f:
        assert order == [("fetch", "d1")] and f.read() == fake.o["t/d1/manifest.json"][0], order
    try:
        cs.localize(parent2, to, "t", links, remove=False, drop_first=True)
        raise AssertionError("drop_first without remove ran")
    except ValueError:
        pass
    print("19 ok: drop_first deletes covered loose sets first, then fetches them; uncovered stay; a set that did "
          "not land, or whose manifest on disk is not the bucket's, stays wanted and the rerun fetches it alone")

    # 20. a dropped download is started again (FETCH_TRIES in all) and the set completes; one that never comes down
    # stops its set, nothing it downloaded left staged and no manifest
    shutil.rmtree(os.path.join(to, "t", "s8"))
    k8 = sorted(k for k in fake.o if k.startswith("t/s8/shard-") and k.endswith(".tar"))
    waits, keep_sleep = [], cs.time.sleep
    cs.time.sleep = waits.append
    try:
        fake.dfail[k8[1]] = 1
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            assert cs.fetch("s8", "t", to) is True
        assert waits == [cs.SEND_WAIT] and f"try 2 of {cs.FETCH_TRIES}" in out.getvalue(), (waits, out.getvalue())
        shutil.rmtree(os.path.join(to, "t", "s8"))
        waits.clear()
        fake.dfail[k8[1]] = 99
        with contextlib.redirect_stdout(io.StringIO()):
            assert cs.fetch("s8", "t", to) is False
        assert waits == [cs.SEND_WAIT, cs.SEND_WAIT * 2], waits
        assert not os.path.exists(os.path.join(to, "t", "s8", "manifest.json"))
        assert not [x for x in os.listdir(cs.STAGE) if x.startswith("fetch--")], os.listdir(cs.STAGE)
    finally:
        cs.time.sleep = keep_sleep
        fake.dfail.clear()
    print("20 ok: a dropped download is tried again and its set completes; one that never comes down stops the set "
          "with nothing left staged")

    # 21. the bundles disk goes mid-write (copyfile raises): the error is not swallowed, and nothing is left staged,
    # neither the shard being written nor the ones downloaded ahead of it
    real_copy = shutil.copyfile
    calls = [0]

    def gone_copy(a, b, **k):
        calls[0] += 1
        if calls[0] == 2:
            raise OSError("the device is not ready")
        return real_copy(a, b, **k)
    shutil.copyfile = gone_copy
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            cs.fetch("s8", "t", to)
        raise AssertionError("a write error was swallowed")
    except OSError:
        pass
    finally:
        shutil.copyfile = real_copy
    assert calls[0] == 2 and not [x for x in os.listdir(cs.STAGE) if x.startswith("fetch--")], os.listdir(cs.STAGE)
    assert not os.path.exists(os.path.join(to, "t", "s8", "manifest.json"))
    print("21 ok: a write that fails mid-set raises, and leaves nothing staged")


def test_repeat(tmp):
    """A repeat push never calls a stale bucket complete (audit H-11)."""
    fake = bucket(tmp)
    src = os.path.join(tmp, "set")
    write(src, ["a/1", "b/1", "c/1"])

    def held(rel):
        rows = [json.loads(x) for x in gzip.decompress(fake.o["t/s/index.jsonl.gz"][0]).decode().splitlines()]
        r = next(r for r in rows if r["p"] == rel)
        return fake.o["t/s/shard-%05d.tar" % r["s"]][0][r["o"]:r["o"] + r["n"]]

    def local(rel):
        with open(os.path.join(src, *rel.split("/")), "rb") as f:
            return f.read()

    def push(**k):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            ok = cs.push(src, "s", "t", SMALL_SHARD, 2, **k)
        return ok, out.getvalue()
    assert push()[0] is True
    sends = dict(fake.sends)
    ok, log = push()
    assert ok and "already complete" in log and fake.sends == sends, log

    write(src, ["d/1"], age=0)
    assert push()[0] is True and held("d/1") == local("d/1"), "a file added after the push is not in the bucket"
    print("r1 ok: a file added to a pushed folder goes up on the next push")

    write(src, ["b/1"], age=0)                     # same size, other content
    assert push()[0] is True and held("b/1") == local("b/1"), "a rewritten file is stale in the bucket"
    print("r2 ok: a file rewritten at the same size goes up on the next push")

    write(src, ["a/1"])                            # other content, an old time: only --force reads it
    ok, log = push(force=True)
    assert ok and held("a/1") == local("a/1"), "--force left the old content in the bucket: " + log
    print("r3 ok: --force compares content")

    os.remove(os.path.join(src, "c", "1"))
    write(src, ["e/1"], age=0)
    before = dict(fake.o)
    ok, log = push()
    assert ok is False and "NOT complete" in log and "--force" in log and fake.o == before, log
    print("r4 ok: a folder that lost files is not pushed over the bucket's set without --force")


def main():
    if os.name != "nt":            # set locks are msvcrt's and localize removes NTFS junctions: as the tool, Windows only
        sys.exit("cloud_store and these tests run on Windows only")
    for test in (test_unreadable, test_resend, test_localize, test_repeat):
        tmp = tempfile.mkdtemp(prefix="cloud_store_test-")
        try:
            test(tmp)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    print("ALL OK")


if __name__ == "__main__":
    main()

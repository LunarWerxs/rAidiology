"""An unpack cut short and gone on with, and `fetch --again` (tools/fetch_public.py). Tiny made-up tars in a temp
folder, two folders standing for two disks; no network and no real dataset.

Why. The download is deleted once a set is unpacked, so "done" must mean every file is in the folder a reader sees:
- a resume goes on in the folder the progress marks belong to, whatever disks are offered;
- marks from before that folder was recorded are checked against the folder before they are trusted;
- a file fetched again is unpacked again.

    python tools/test_unpack_resume.py
"""
import contextlib
import io
import json
import os
import shutil
import sys
import tarfile
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
W = tempfile.mkdtemp(prefix="unpack-resume-")
E, G, ARCH, DS = (os.path.join(W, *p) for p in (("diskE", "public"), ("diskG", "cold"), ("arch",), ("ds",)))
os.environ.update(RAIDIOLOGY_ARCHIVE=ARCH, RAIDIOLOGY_DATASETS=DS, RAIDIOLOGY_WORK=os.path.join(W, "work"),
                  RAIDIOLOGY_WORKING=G + ";" + E, RAIDIOLOGY_TURN_DRIVES="", RAIDIOLOGY_SPARE=G, RAIDIOLOGY_COLD=G,
                  RAIDIOLOGY_SHARE=G, RAIDIOLOGY_UNPACK_VIA="", RAIDIOLOGY_UNPACK_TO="")
sys.path[:0] = [os.path.dirname(HERE), HERE]
import fetch_public as fp  # noqa: E402
from core import fetch  # noqa: E402

fp.LICENSING = os.path.join(W, "LIC.md")
fp.WORKING_RESERVE = fp.ARCHIVE_RESERVE = 0
fp.CACHE_ROOTS = [os.path.join(W, "cache")]
fp.land_licensing = lambda: None
fetch.room = lambda p, passing=False: 1e12
real_drive = fp._drive


def drive(p):
    p = os.path.abspath(p)
    for n in ("diskE", "diskG"):
        if os.path.join(W, n).lower() in p.lower():
            return os.path.join(W, n)
    return real_drive(p)


fp._drive = drive
fp._vias = lambda via: [os.path.join(W, "diskE")] if via else []
NAME = next(n for n, s in fp.BY_NAME.items() if not s.get("packed") and not s.get("cold"))
SRC = os.path.join(ARCH, NAME)
LINK = os.path.join(DS, "public", NAME)


class Kill(BaseException):
    pass


def quiet(fn, *a):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return fn(*a)


def reset():
    if os.path.lexists(LINK):
        (os.unlink if os.path.islink(LINK) else os.rmdir)(LINK)
    for d in (os.path.join(W, "diskE"), os.path.join(W, "diskG"), ARCH, DS):
        shutil.rmtree(d, ignore_errors=True)
    for d in (E, G, SRC):
        os.makedirs(d)
    open(fp.LICENSING, "w").close()
    fp._CLAIMS.clear()


def record():
    with open(os.path.join(SRC, "fetch.json")) as f:
        return json.load(f)


def make_set(tars):
    """A landed set: {archive name: (member folder, member count, member size)}."""
    reset()
    for name, (pre, n, size) in tars.items():
        with tarfile.open(os.path.join(SRC, name), "w") as t:
            for i in range(n):
                m = tarfile.TarInfo("%s/%02d.bin" % (pre, i))
                m.size, m.mtime = size, 1700000000 + i
                t.addfile(m, io.BytesIO(bytes([i + 1]) * size))
    files = {f: {"size": os.path.getsize(os.path.join(SRC, f)), "mtime": 0} for f in os.listdir(SRC)}
    with open(os.path.join(SRC, "fetch.json"), "w") as f:
        json.dump({"status": "done", "files": files, "bytes": 1}, f)


def cut_between_archives():
    make_set({"a.tar": ("a", 5, 1000), "b.tar": ("b", 5, 2000)})
    real = fetch.unpack

    def cut(p, *a, **k):
        if p.endswith("b.tar"):
            raise Kill
        return real(p, *a, **k)
    fetch.unpack = cut
    try:
        quiet(fp.unpack_set, NAME, "E:")
    except Kill:
        pass
    finally:
        fetch.unpack = real
    fp._CLAIMS.clear()


def cut_inside_a_released_tar():
    make_set({"big.tar": ("big", 40, 1 << 20)})
    saved = fetch.UNTAR_RELEASE_MIN, fetch.UNTAR_RELEASE_LAG, fetch.UNTAR_RELEASE_STEP, fetch.UNTAR_HELD
    real, seen = fetch._release, []

    def cut(p, end, members):
        real(p, end, members)
        seen.append(end)
        if len(seen) == 5:
            raise Kill
    fetch.UNTAR_RELEASE_MIN, fetch.UNTAR_RELEASE_LAG, fetch.UNTAR_RELEASE_STEP = 1, 4 << 20, 4 << 20
    fetch.UNTAR_HELD = 1 << 20
    fetch._release = cut
    try:
        quiet(fp.unpack_set, NAME, "E:")
    except Kill:
        pass
    finally:
        fetch._release = real
        fetch.UNTAR_RELEASE_MIN, fetch.UNTAR_RELEASE_LAG, fetch.UNTAR_RELEASE_STEP, fetch.UNTAR_HELD = saved
    assert os.path.exists(os.path.join(SRC, "big.tar.released"))
    fp._CLAIMS.clear()


def old_record():
    """The record as the code before this left it: progress marks, no folder."""
    d = record()
    d.pop("unpack_target", None)
    with open(os.path.join(SRC, "fetch.json"), "w") as f:
        json.dump(d, f)


def whole(n):
    assert len(fp._tree(LINK)) == n, "a reader finds %d of %d files" % (len(fp._tree(LINK)), n)
    assert not [f for f in os.listdir(SRC) if f.endswith(".tar")] and record()["unpacked"]


def test_resume_between_archives_goes_on_in_its_folder():
    cut_between_archives()
    quiet(fp.unpack_set, NAME)
    whole(10)


def test_resume_inside_a_released_tar_goes_on_in_its_folder():
    cut_inside_a_released_tar()
    quiet(fp.unpack_set, NAME)
    whole(40)


def test_an_old_record_is_checked_against_the_folder():
    for cut, n in ((cut_between_archives, 10), (cut_inside_a_released_tar, 40)):
        cut()
        old_record()
        quiet(fp.unpack_set, NAME)
        whole(n)


def test_a_folder_that_is_gone_starts_again():
    cut_between_archives()
    shutil.rmtree(os.path.join(E, NAME))
    quiet(fp.unpack_set, NAME)
    whole(10)


def test_a_released_tar_whose_folder_is_gone_keeps_the_download():
    for old in (False, True):
        cut_inside_a_released_tar()
        if old:
            old_record()
        shutil.rmtree(os.path.join(E, NAME))
        try:
            quiet(fp.unpack_set, NAME)
            raise AssertionError("unpacked %d of 40 and called it done" % len(fp._tree(LINK)))
        except fetch.FetchError:
            pass
        assert os.path.exists(os.path.join(SRC, "big.tar")) and not record().get("unpacked")


def test_again_unpacks_the_corrected_file():
    reset()
    served = {"labels.csv": b"id,label\n1,WRONG\n"}

    def listing(s, ctx):
        got = fetch.Listing.__new__(fetch.Listing)
        got.licence, got.source, got.notes, got.skipped = "x", "x", [], []
        got.files = [fetch.Entry(n, len(b), "http://x/" + n, None) for n, b in served.items()]
        return got

    def download(e, dst, ctx, label):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with open(dst, "wb") as f:
            f.write(served[e.name])
        return {"size": len(served[e.name]), "mtime": int(os.path.getmtime(dst)), "checked": "x"}

    def shrunk(n):
        r = fp.Record(n)
        r.data.update(shrunk={"shrunk": 0})
        r.save(True)
    real = fp.listing, fp.checked_licence, fetch.download, fp.shrink_set, sys.argv
    fp.listing, fp.checked_licence, fetch.download, fp.shrink_set = listing, lambda s, got: ["x"], download, shrunk

    def run(*a):
        sys.argv = ["fetch_public.py", "fetch", NAME, *a]
        try:
            quiet(fp.main)
        except SystemExit as e:
            assert not e.code, e.code
        with open(os.path.join(LINK, "labels.csv"), "rb") as f:
            assert f.read() == served["labels.csv"], "the working copy does not match the record"
    try:
        run()
        served["labels.csv"] = b"id,label\n1,CORRECTED\n"
        run("--again")
    finally:
        fp.listing, fp.checked_licence, fetch.download, fp.shrink_set, sys.argv = real


if __name__ == "__main__":
    fails = 0
    for name, fn in [(k, v) for k, v in globals().items() if k.startswith("test_")]:
        try:
            fn()
            print("ok    " + name)
        except BaseException as e:  # noqa: BLE001
            fails += 1
            print("FAIL  %s: %s: %s" % (name, type(e).__name__, e))
    if os.path.lexists(LINK):
        (os.unlink if os.path.islink(LINK) else os.rmdir)(LINK)
    shutil.rmtree(W, ignore_errors=True)
    print("unpack resume tests: %s" % ("PASS" if not fails else "%d FAILED" % fails))
    sys.exit(1 if fails else 0)

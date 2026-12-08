"""Self-test for tools/fetch_public.py's mover and staging disks (decisions D22, D30, D31), on throwaway folders:
_copy_tree's copy and its choke bars, the stay-on-the-cold-disk rule, the staging-disk order and lock, and finish_move.
Each check runs in its own process (they stub module globals, time.sleep among them) in a fresh temp folder, removed
after junction-safely; no real set, drive lock or record is touched.

Run: python tools/selftest_mover.py [check ...]   (exits non-zero when a check fails)
"""
import os
import stat
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [REPO, os.path.join(REPO, "tools")]


def _is_link(p):
    st = os.lstat(p)
    return stat.S_ISLNK(st.st_mode) or bool(getattr(st, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def _clear(tmp):
    """The test folder removed, junction-safe: a link left in it is reported and pruned (the link itself, never what
    it points at) before anything is walked. What could not be removed (a file still held open) is reported, not
    raised, so the check's own failures are the ones read."""
    left = []

    def gone(rm, p):
        try:
            rm(p)
        except OSError as e:
            left.append("not removed: %s (%s)" % (p, e.strerror))

    for dp, dn, fn in os.walk(tmp, topdown=True):
        for x in [x for x in dn if _is_link(os.path.join(dp, x))]:
            left.append("a link left in the test folder: %s" % os.path.join(dp, x))
            gone(os.rmdir, os.path.join(dp, x))
            dn.remove(x)
    for dp, dn, fn in os.walk(tmp, topdown=False):
        for f in fn:
            gone(os.remove, os.path.join(dp, f))
        for x in dn:
            gone(os.rmdir, os.path.join(dp, x))
    gone(os.rmdir, tmp)
    return left


def check_copy_tree():
    """fetch_public._copy_tree: every file copied byte for byte with its times, empty folders kept, a file already
    whole skipped (a move cut short goes on), a half-copied one copied again, a big file streamed."""
    import filecmp
    import tempfile

    import fetch_public as fp

    tmp = tempfile.mkdtemp(prefix="ct_")
    fails = []
    try:
        src, dst = os.path.join(tmp, "src"), os.path.join(tmp, "dst")
        fp.MOVE_WHOLE = 3 << 20                         # a 4 MB file counts as big here
        fp.MOVE_HELD = 2 << 20                          # and the window fills past its bound once
        for i in range(300):
            p = os.path.join(src, "p%03d" % (i // 3), "left", "CC", "im%d.dcm" % i)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "wb") as f:
                f.write(os.urandom(1000 + 997 * i))
        with open(os.path.join(src, "big.bin"), "wb") as f:
            f.write(os.urandom(4 << 20))
        os.makedirs(os.path.join(src, "empty", "deeper"))
        dirs = []
        files = fp._tree(src, dirs)
        # a run cut short: one file whole (kept), one half-written (copied again)
        whole = os.path.join("p000", "left", "CC", "im0.dcm")
        half = os.path.join("p001", "left", "CC", "im4.dcm")
        for rel in (whole, half):
            os.makedirs(os.path.join(dst, os.path.dirname(rel)), exist_ok=True)
        fp.shutil.copy2(os.path.join(src, whole), os.path.join(dst, whole))
        marker = os.stat(os.path.join(dst, whole)).st_ino or os.stat(os.path.join(dst, whole)).st_ctime_ns
        with open(os.path.join(dst, half), "wb") as f:
            f.write(b"half")
        fp._copy_tree(src, dst, files, dirs)
        got = fp._tree(dst)
        if got != files:
            fails.append("sizes differ: %d files against %d" % (len(got), len(files)))
        for rel in files:
            a, b = os.path.join(src, rel), os.path.join(dst, rel)
            if not filecmp.cmp(a, b, shallow=False):
                fails.append("bytes differ: %s" % rel)
            if abs(os.stat(a).st_mtime - os.stat(b).st_mtime) >= 0.01:
                fails.append("time differs: %s" % rel)
        if not os.path.isdir(os.path.join(dst, "empty", "deeper")):
            fails.append("empty folder not made")
        if (os.stat(os.path.join(dst, whole)).st_ino or os.stat(os.path.join(dst, whole)).st_ctime_ns) != marker:
            fails.append("a whole file was copied again")
        print("copied %d files (%.1f MB), %d folders" % (len(files), sum(files.values()) / 1e6, len(dirs)))
    finally:
        fails.extend(_clear(tmp))
    return fails


def check_choke():
    """fetch_public's D22 rest in the mover, with D31's bars: a copy whose writes crawl raises DiskChoking (and leaves
    what it copied for the next try to skip), a healthy one does not, small files are judged by their own bar, writing
    on through a choke rests after MOVE_THROUGH_S; moved_on rests and goes on, and stops once moved."""
    import tempfile

    import fetch_public as fp

    tmp = tempfile.mkdtemp(prefix="ck_")
    fails = []
    try:
        src = os.path.join(tmp, "src")
        for i in range(60):
            p = os.path.join(src, "d%02d" % i, "f.bin")
            os.makedirs(os.path.dirname(p))
            with open(p, "wb") as f:
                f.write(os.urandom(200_000))
        dirs = []
        files = fp._tree(src, dirs)
        # a healthy disk: no choke
        fp._copy_tree(src, os.path.join(tmp, "ok"), files, dirs)
        if fp._tree(os.path.join(tmp, "ok")) != files:
            fails.append("healthy copy incomplete")
        # a choking disk: every write takes 0.05 s for 0.2 MB (4 MB/s), the small files' bar raised to 50 MB/s over
        # 0.3 s
        # (allowed: 0.02 s a file plus 0.004 s for its bytes)
        fp.MOVE_SLOW_S, fp.MOVE_SLOW_MBS_SMALL = 0.3, 50
        real_copystat = fp.shutil.copystat
        lag = [0.05]

        def slow_copystat(a, b):
            fp.time.sleep(lag[0])
            return real_copystat(a, b)

        fp.shutil.copystat = slow_copystat
        try:
            fp._copy_tree(src, os.path.join(tmp, "slow"), files, dirs)
            fails.append("a choking disk raised nothing")
        except fp.DiskChoking as e:
            n = len(fp._tree(os.path.join(tmp, "slow")))
            print("choked as it should: %s, after %d of %d files" % (e, n, len(files)))
            if not 0 < n < len(files):
                fails.append("choked after %d files" % n)
        # tiny files (1 KB) on a healthy disk, 0.003 s each: far under 8 MB/s, yet no choke (speed alone called it one);
        # the same files at 0.1 s each choke
        tiny = os.path.join(tmp, "tiny")
        for i in range(300):
            with open(os.path.join(tiny, "t%03d.mhd" % i) if os.path.isdir(tiny) else (os.makedirs(tiny) or
                      os.path.join(tiny, "t%03d.mhd" % i)), "wb") as f:
                f.write(b"h" * 1000)
        tdirs = []
        tfiles = fp._tree(tiny, tdirs)
        fp.MOVE_SLOW_MBS_SMALL = 8
        lag[0] = 0.003
        try:
            fp._copy_tree(tiny, os.path.join(tmp, "tiny_ok"), tfiles, tdirs)
        except fp.DiskChoking as e:
            fails.append("tiny files on a healthy disk choked: %s" % e)
        lag[0] = 0.1
        try:
            fp._copy_tree(tiny, os.path.join(tmp, "tiny_slow"), tfiles, tdirs)
            fails.append("tiny files at 0.1 s each raised nothing")
        except fp.DiskChoking as e:
            print("tiny files choked as they should: %s" % e)
        # the bar by the stretch's file size (MOVE_SMALL_FILE lowered to 1 MB here): small files at ~6.5 MB/s (0.03 s
        # for 0.2 MB) pass under the small bar (3) even with the big bar at 50; a 3 MB file (over MOVE_WHOLE, lowered to
        # 1 MB) at 6 MB/s then chokes under the big bar; the small bar raised to 50 catches the small files themselves;
        # and small files written on through a choke rest anyway after MOVE_THROUGH_S
        mixed = os.path.join(tmp, "mixed")
        for i in range(30):
            with open(os.path.join(mixed, "s%02d.bin" % i) if os.path.isdir(mixed) else (os.makedirs(mixed) or
                      os.path.join(mixed, "s%02d.bin" % i)), "wb") as f:
                f.write(os.urandom(200_000))
        with open(os.path.join(mixed, "big.bin"), "wb") as f:
            f.write(os.urandom(3_000_000))
        mdirs = []
        mfiles = fp._tree(mixed, mdirs)
        real_copy2, real_whole, real_small = fp.shutil.copy2, fp.MOVE_WHOLE, fp.MOVE_SMALL_FILE
        fp.MOVE_WHOLE = fp.MOVE_SMALL_FILE = 1 << 20

        def slow_copy2(a, b):
            fp.time.sleep(0.5)
            return real_copy2(a, b)

        fp.shutil.copy2 = slow_copy2
        lag[0] = 0.03
        fp.MOVE_SLOW_MBS, fp.MOVE_SLOW_MBS_SMALL = 50, 3
        try:
            fp._copy_tree(mixed, os.path.join(tmp, "mixed_a"), mfiles, mdirs)
            fails.append("a big file at 6 MB/s under a bar of 50 raised nothing")
        except fp.DiskChoking as e:
            n = len(fp._tree(os.path.join(tmp, "mixed_a")))
            if n != 31:                                # every small file written, the big one too, then the choke
                fails.append("the small files choked under their own bar (%d of 31 written): %s" % (n, e))
            else:
                print("big pass choked as it should, small pass written whole: %s" % e)
        fp.MOVE_SLOW_MBS_SMALL = 50
        try:
            fp._copy_tree(mixed, os.path.join(tmp, "mixed_b"), mfiles, mdirs)
            fails.append("small files at 6.5 MB/s under a small bar of 50 raised nothing")
        except fp.DiskChoking as e:
            if os.path.exists(os.path.join(tmp, "mixed_b", "big.bin")):
                fails.append("the small bar's choke came only in the big pass")
            else:
                print("small pass choked under its own bar: %s" % e)
        fp.MOVE_SLOW_MBS_SMALL, fp.MOVE_THROUGH_S = 3, 0.6
        try:
            fp._copy_tree(mixed, os.path.join(tmp, "mixed_c"), mfiles, mdirs)
            fails.append("small files written on through a choke past MOVE_THROUGH_S raised nothing")
        except fp.DiskChoking as e:
            n = len(fp._tree(os.path.join(tmp, "mixed_c")))
            if "through a choke" not in str(e) or not 0 < n < 30:
                fails.append("the through-a-choke cap: %s after %d files" % (e, n))
            else:
                print("rested after writing on through a choke: %s, after %d files" % (e, n))
        fp.shutil.copy2, fp.MOVE_WHOLE, fp.MOVE_SMALL_FILE = real_copy2, real_whole, real_small
        fp.MOVE_SLOW_MBS_SMALL, fp.MOVE_THROUGH_S = 3, 30 * 60
        # the bars from the environment: a positive number, else the default (0 would divide by zero mid-copy)
        for v, want in (("5", 5.0), ("0", 3), ("-2", 3), ("abc", 3), ("", 3)):
            os.environ["ZZ_MBS"] = v
            if fp._env_mbs("ZZ_MBS", 3) != want:
                fails.append("_env_mbs(%r) is %r, not %r" % (v, fp._env_mbs("ZZ_MBS", 3), want))
        os.environ.pop("ZZ_MBS")
        fp.shutil.copystat = real_copystat
        fp.MOVE_SLOW_S, fp.MOVE_SLOW_MBS = 30, 8
        # moved_on: one choke, a rest, then the move; it stops once moved (staged cleared), and on "already there"
        calls, rests = [], []
        state = {"staged": True}
        fp.staged = lambda name: state["staged"]
        fp.finish_move = lambda name: None
        fp.record_licensing = lambda: 0
        fp.locked = lambda s, work: work(s)
        fp.DISK_REST_S = 7
        fp.time.sleep = lambda t: rests.append(t)

        def fake_move(name, cold, to=None):
            calls.append(name)
            if len(calls) == 1:
                raise fp.DiskChoking("G: writes at 0.8 MB/s")
            state["staged"] = False

        fp.move_tier = fake_move
        r = fp.moved_on({"name": "zz"}, "G:")
        if (r["status"], len(calls), rests) != ("done", 2, [7]):
            fails.append("moved_on: %r, %d calls, rests %r" % (r, len(calls), rests))
        calls.clear()
        rests.clear()
        state["staged"] = True
        fp.move_tier = lambda name, cold, to=None: calls.append(name)   # "already on G:": staged left as it was
        r = fp.moved_on({"name": "zz"}, "G:")
        if (r["status"], len(calls)) != ("done", 1):
            fails.append("moved_on looped on an already-moved set: %r, %d calls" % (r, len(calls)))
    finally:
        fails.extend(_clear(tmp))
    return fails


def check_stay():
    """fetch_public's stay-on-the-cold-disk rule for a move that chokes (D31): could_stay's sums, _staged_bytes over
    the records, stay_put removing only the set's own files from the partial copy (and nothing under a link), and
    moved_on staying rather than resting when could_stay says so."""
    import json
    import tempfile

    import fetch_public as fp
    from core import fetch

    tmp = tempfile.mkdtemp(prefix="st_")
    fails = []


    def put(p, n):
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as f:
            f.write(b"x" * n)


    def rec(name, **d):
        os.makedirs(os.path.join(fp.ARCHIVE, name), exist_ok=True)
        with open(os.path.join(fp.ARCHIVE, name, "fetch.json"), "w", encoding="utf-8") as f:
            json.dump(dict(name=name, **d), f)


    try:
        fp.ARCHIVE = os.path.join(tmp, "archive")
        here = os.path.splitdrive(tmp)[0]
        done = dict(unpacked="t", shrunk="t")
        # _staged_bytes: two sets staged on this drive count, the asking set, an unstaged one and one elsewhere do not
        for n, size in (("a", 100), ("b", 50), ("me", 7), ("loose", 9)):
            put(os.path.join(tmp, "wc", n, "d", "f.bin"), size)
        rec("a", staged=here, working_copy=os.path.join(tmp, "wc", "a"), **done)
        rec("b", staged=here, working_copy=os.path.join(tmp, "wc", "b"), **done)
        rec("me", staged=here, working_copy=os.path.join(tmp, "wc", "me"), **done)
        rec("loose", working_copy=os.path.join(tmp, "wc", "loose"), **done)
        rec("far", staged="Q:", working_copy="Q:/nowhere/far", **done)
        got = fp._staged_bytes(fp._drive(tmp), "me")
        if got != 150:
            fails.append("_staged_bytes: %r, not 150" % got)
        # could_stay: H: (a cold home) at room -106 GB stays with 145 GB staged beside it, not with 50 GB; E: never
        real = (fp.fetch.room, fp._staged_bytes, fp._claimed)
        fp._claimed = lambda drive: 0
        fp.fetch.room = lambda path, passing=False: -106e9
        for src, beside, want in (("H:/rAidiology/cold/x", 145e9, True), ("H:/rAidiology/cold/x", 50e9, False),
                                  ("E:/rAidiology/Datasets/public/x", 900e9, False)):
            fp._staged_bytes = lambda drive, but, b=beside: b
            if fp.could_stay("x", src) != want:
                fails.append("could_stay(%s, %.0f GB beside) is not %s" % (src, beside / 1e9, want))
        fp._claimed = lambda drive: 40e9                # 145 - 106 - 40 < 0: what is still to be written counts
        fp._staged_bytes = lambda drive, but: 145e9
        if fp.could_stay("x", "H:/rAidiology/cold/x"):
            fails.append("could_stay ignored the claims still to be written")
        fp.fetch.room, fp._staged_bytes, fp._claimed = real
        # stay_put: the record unstaged with a note; the set's files gone from the partial copy, an outside file and its
        # folder kept, the folders left empty removed, the copy's root kept while something is in it
        src = os.path.join(tmp, "wc", "me")
        dirs = []
        files = fp._tree(src, dirs)
        dst = os.path.join(tmp, "partial", "me")
        put(os.path.join(dst, "d", "f.bin"), 3)          # cut short: a different size is still the set's own file
        os.makedirs(os.path.join(dst, "e", "deeper"))
        put(os.path.join(dst, "keep", "mine.txt"), 1)
        gone = fp.stay_put("me", dst, files, dirs + ["e", os.path.join("e", "deeper")], "a test")
        d = json.load(open(os.path.join(fp.ARCHIVE, "me", "fetch.json"), encoding="utf-8"))
        left = sorted(os.path.relpath(os.path.join(a, x), dst) for a, ds, fs in os.walk(dst) for x in ds + fs)
        if gone != 1 or "staged" in d or "a test" not in " ".join(d.get("notes", [])):
            fails.append("stay_put: %d gone, record %r" % (gone, d))
        if left != ["keep", os.path.join("keep", "mine.txt")]:
            fails.append("stay_put left %r" % left)
        # a link inside the copy: nothing removed
        rec("me", staged=here, working_copy=src, **done)
        dst2 = os.path.join(tmp, "partial", "me2")
        put(os.path.join(dst2, "d", "f.bin"), 7)
        put(os.path.join(tmp, "outside", "precious.bin"), 5)
        fetch.junction(os.path.join(dst2, "j"), os.path.join(tmp, "outside"))
        try:
            gone = fp.stay_put("me", dst2, {"d\\f.bin": 7, "j\\precious.bin": 5}, ["d", "j"], "a test")
            if gone or not os.path.exists(os.path.join(tmp, "outside", "precious.bin")) \
                    or not os.path.exists(os.path.join(dst2, "d", "f.bin")):
                fails.append("stay_put removed files beside a link (%d)" % gone)
        finally:
            os.rmdir(os.path.join(dst2, "j"))          # the junction itself, never what it points at
        # moved_on: a choke on a set that could stay stays (no rest, no second move); one that could not rests
        calls, rests, stays = [], [], []
        state = {"staged": True}
        fp.staged = lambda name: state["staged"]
        fp.finish_move = lambda name: None
        fp.record_licensing = lambda: 0
        fp.locked = lambda s, work: work(s)
        fp.DISK_REST_S = 7
        fp.time.sleep = lambda t: rests.append(t)
        fp.stay_put = lambda name, dst, files, dirs, why: stays.append((name, dst, why)) or 0

        def choke(name, cold, to=None):
            calls.append(name)
            if len(calls) == 1:
                e = fp.DiskChoking("G: writes at 0.2 MB/s")
                e.src, e.dst, e.files, e.dirs = "H:/rAidiology/cold/zz", "G:/rAidiology/cold/zz", {}, []
                raise e
            state["staged"] = False

        fp.move_tier = choke
        fp.could_stay = lambda name, src: True
        r = fp.moved_on({"name": "zz"}, "G:")
        if (r["status"], len(calls), rests, [s[1] for s in stays]) != ("done", 1, [], ["G:/rAidiology/cold/zz"]):
            fails.append("moved_on did not stay: %r, %d calls, rests %r, stays %r" % (r, len(calls), rests, stays))
        calls.clear(), rests.clear(), stays.clear()
        state["staged"] = True
        fp.could_stay = lambda name, src: False
        r = fp.moved_on({"name": "zz"}, "G:")
        if (r["status"], len(calls), rests, stays) != ("done", 2, [7], []):
            fails.append("moved_on did not rest: %r, %d calls, rests %r, stays %r" % (r, len(calls), rests, stays))
    finally:
        fails.extend(_clear(tmp))
    return fails


def check_vias():
    """fetch_public's staging-disk order (UNPACK_VIA as a list, D30): the first disk with room, a folder left by a run
    cut short gone on with, loose files on the download's own disk first, the lock held across every staging disk (H:'s
    held by a child process here, so a run asking for E: and H: gets none and gives E:'s back)."""
    import tempfile

    import fetch_public as fp

    tmp = tempfile.mkdtemp(prefix="vias_")
    croot = os.path.join(tmp, "public")
    os.makedirs(croot)
    fp.LINKS = os.path.join(tmp, "links")          # no junction for the test set
    os.makedirs(fp.LINKS)
    fp.WORKING = ["G:/rAidiology/cold", "E:/rAidiology/Datasets/public", "D:/rAidiology/Datasets/public", croot]
    ROOM = {}
    calls = []


    def fake_claim(path, need, reserve, label, wait=True, passing=False):
        d = fp._drive(path)
        calls.append((d, need, wait, passing))
        return {"drive": d} if ROOM.get(d) else None


    fp.claim = fake_claim
    fails = []


    def check(what, got, want):
        if got != want:
            fails.append("%s: got %r, want %r" % (what, got, want))


    C = fp._drive(croot)
    via = "E:;D:;" + croot
    check("vias", fp._vias(via), ["E:\\", "D:\\", C])

    ROOM.update({"E:\\": False, "D:\\": True, C: True})
    t, _ = fp._working_target("zz-set", 10, 5, croot, via)
    check("first with room", fp._drive(t), "D:\\")
    check("E: tried without waiting", calls[0][:3], ("E:\\", 10, False))
    check("staging line on an SSD too", calls[0][3], True)

    calls.clear()
    ROOM.update({"E:\\": False, "D:\\": False, C: True})
    t, _ = fp._working_target("zz-set", 10, 5, croot, via)
    check("last waits", (fp._drive(t), calls[-1][2]), (C, True))
    check("beside on the download's disk", calls[-1][1], 5)

    calls.clear()
    ROOM.update({"E:\\": True, "D:\\": True, C: True})
    t, _ = fp._working_target("zz-set", 10, 5, croot, via, loose=True)
    check("loose: download's disk first", fp._drive(t), C)

    os.makedirs(os.path.join(croot, "zz-left"))
    calls.clear()
    t, _ = fp._working_target("zz-left", 10, 5, os.path.join(tmp, "src"), via)
    check("left folder gone on with", os.path.normcase(t), os.path.normcase(os.path.join(croot, "zz-left")))
    check("only its disk claimed", [c[0] for c in calls], [C])

    # another run holding H:'s lock: a child process takes it, so the test needs no live job; each disk's lock file is
    # put in the test folder (here and in the child), so a running unpack job's real locks are never taken
    locks = os.path.join(tmp, "locks")
    fp._vias = lambda via: [os.path.join(locks, v.strip()[0]) for v in via.split(";") if v.strip()]
    child = ("import os, sys, time; sys.path[:0] = [%r, %r]; import fetch_public as fp; "
             "fp._vias = lambda via: [os.path.join(%r, v.strip()[0]) for v in via.split(';') if v.strip()]; "
             "h = fp.staging_lock('H:'); print('held' if h else 'none', flush=True); time.sleep(60)"
             % (REPO, os.path.join(REPO, "tools"), locks))
    holder = subprocess.Popen([sys.executable, "-c", child], stdout=subprocess.PIPE, text=True,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        check("the child holds H:", holder.stdout.readline().strip(), "held")
        check("H: held by another run", fp.staging_lock("H:"), None)
        check("E: and H: asked: none", fp.staging_lock("E:;H:"), None)
    finally:
        holder.kill()
        holder.wait()
    h = fp.staging_lock("E:")
    check("E: given back when H: was refused", type(h).__name__, "list")
    for f in h or []:
        f.close()


    fails.extend(_clear(tmp))
    return fails


def check_finish_move():
    """Check fetch_public's finish_move, unfinished_move and staging_lock on throwaway folders (no real set touched).
    Usage: python -I test_finish_move.py <repo>"""
    import json
    import tempfile

    repo = REPO
    tmp = tempfile.mkdtemp(prefix="fm_test_")
    os.environ["RAIDIOLOGY_ARCHIVE"] = os.path.join(tmp, "archive")
    os.environ["RAIDIOLOGY_DATASETS"] = os.path.join(tmp, "Datasets")
    import fetch_public as fp
    from core import fetch

    assert fp.ARCHIVE.startswith(tmp) and fp.LINKS.startswith(tmp), (fp.ARCHIVE, fp.LINKS)
    os.makedirs(fp.LINKS)
    fails = []


    def check(cond, what):
        print(("ok   " if cond else "FAIL ") + what)
        if not cond:
            fails.append(what)


    def make(root, files):
        for rel, data in files.items():
            p = os.path.join(root, *rel.split("/"))
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "wb") as f:
                f.write(data)


    def setup(name, old_files, new_files, rec):
        old, new = os.path.join(tmp, "H", name), os.path.join(tmp, "G", name)
        make(old, old_files)
        make(new, new_files)
        fetch.junction(os.path.join(fp.LINKS, name), new)
        os.makedirs(os.path.join(fp.ARCHIVE, name))
        rec = {k: (v.replace("{old}", old).replace("{new}", new) if isinstance(v, str) else v) for k, v in rec.items()}
        if "moved" in rec:
            rec["moved"] = [{"from": old, "to": new, "at": "x"}]
        with open(os.path.join(fp.ARCHIVE, name, "fetch.json"), "w", encoding="utf-8") as f:
            json.dump(rec, f)
        return old, new


    def record(name):
        with open(os.path.join(fp.ARCHIVE, name, "fetch.json"), encoding="utf-8") as f:
            return json.load(f)


    same = {"a/1.dcm": b"x" * 100, "b.txt": b"yy"}
    # 1. killed after the junction moved, before the record: working_copy still the old copy, staged set
    old, new = setup("s1", same, same, {"working_copy": "{old}", "staged": "Q:", "unpacked": "t", "shrunk": {}})
    check(fp.unfinished_move("s1"), "s1: an unfinished move is seen")
    fp.finish_move("s1")
    d = record("s1")
    check(not os.path.exists(old), "s1: the old copy is removed")
    check(os.path.isdir(new) and os.path.exists(os.path.join(new, "a", "1.dcm")), "s1: the junction's copy is whole")
    check(os.path.normcase(d["working_copy"]) == os.path.normcase(new.replace("\\", "/")),
          "s1: the record names the new copy")
    check("staged" not in d, "s1: staged cleared")
    check(not fp.unfinished_move("s1"), "s1: nothing unfinished after")
    # 2. killed while the old copy was being removed: record already says new; the old copy is part gone
    old, new = setup("s2", {"a/1.dcm": b"x" * 100}, same, {"working_copy": "{new}", "moved": True})
    check(fp.unfinished_move("s2"), "s2: a half-removed old copy is seen")
    fp.finish_move("s2")
    check(not os.path.exists(old), "s2: the half-removed old copy is gone")
    check(os.path.exists(os.path.join(new, "b.txt")), "s2: the new copy is untouched")
    # 3. the old copy holds a file the new one lacks: kept
    old, new = setup("s3", {"a/1.dcm": b"x" * 100, "only_here.txt": b"z"}, same,
                     {"working_copy": "{old}", "staged": "Q:", "unpacked": "t", "shrunk": {}})
    fp.finish_move("s3")
    check(os.path.exists(os.path.join(old, "only_here.txt")), "s3: an old copy with a file the new lacks is kept")
    check(record("s3").get("staged") == "Q:", "s3: the record is left as it was")
    # 4. a size that differs: kept
    old, new = setup("s4", {"a/1.dcm": b"x" * 99}, same, {"working_copy": "{old}"})
    fp.finish_move("s4")
    check(os.path.exists(os.path.join(old, "a", "1.dcm")), "s4: an old copy whose file differs in size is kept")
    # 5. nothing to do: the junction and the record agree, no move recorded
    old, new = setup("s5", {}, same, {"working_copy": "{new}"})
    if os.path.exists(old):
        fails.extend(_clear(old))
    check(not fp.unfinished_move("s5"), "s5: a settled set has nothing unfinished")

    for n in ("s1", "s2", "s3", "s4", "s5"):
        os.rmdir(os.path.join(fp.LINKS, n))            # the junctions themselves, never what they point at
    fails.extend(_clear(tmp))
    return fails


CHECKS = {"copy_tree": check_copy_tree, "choke": check_choke, "stay": check_stay, "vias": check_vias,
          "finish_move": check_finish_move}


def main():
    names = sys.argv[1:] or list(CHECKS)
    if len(names) == 1 and os.environ.get("SELFTEST_MOVER_CHILD"):
        fails = CHECKS[names[0]]()
        print("\n".join(fails) or "ALL PASS")
        sys.exit(1 if fails else 0)
    env = dict(os.environ, SELFTEST_MOVER_CHILD="1")
    bad = []
    for name in names:
        r = subprocess.run([sys.executable, os.path.abspath(__file__), name], env=env, capture_output=True, text=True,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        print(("ok   " if r.returncode == 0 else "FAIL ") + name)
        if r.returncode:
            bad.append(name)
            print((r.stdout + r.stderr)[-4000:])
    print("ALL PASS" if not bad else "%d of %d checks failed: %s" % (len(bad), len(names), ", ".join(bad)))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

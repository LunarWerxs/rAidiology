"""Runs ON A FLEET BOX only, from fleet_stage.sh with DATA_ONLY=1 (a cheap CPU rehearsal, no GPU): counts SPIDER's files,
reads the grades, converts three T2 volumes through the loader, then runs TotalSpineSeg on one of them (which also
downloads its weights) under a time limit. Prints what is on disk; exits 1 on a missing piece."""
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # tss.py sits in modalities/spine_mri
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
import spider  # noqa: E402
import tss  # noqa: E402

for m in ("prepare", "match", "rules", "crops", "run_split", "grader"):   # every module the dev run imports
    __import__(m)
    print("import ok:", m)
root = spider.ROOT
for d in ("images", "masks"):
    n = len([f for f in os.listdir(os.path.join(root, d)) if f.endswith(".mha")])
    print(d, n, "mha files")
    assert n > 400, d   # SPIDER: 447 image volumes (spine171f-data)
g = spider.grades()
print("grades", len(g), "discs", g.patient.nunique(), "patients")
ps = spider.patient_series()
print("patient_series", type(ps).__name__, len(ps))
out = os.environ.get("CHECK_OUT", "/mnt/raid/work/spine_check")
os.makedirs(os.path.join(out, "t2"), exist_ok=True)
done = 0
for p, info in sorted(ps.items())[:60]:
    if not info.get("t2"):
        continue
    spider.mha_to_nifti(spider.path("images", info["t2"] + ".mha"), os.path.join(out, "t2", f"{p}.nii.gz"))
    done += 1
    if done == 3:
        break
print("converted", done, "T2 volumes ->", sorted(os.listdir(os.path.join(out, "t2"))))
assert done == 3
print("totalspineseg at", tss.executable(), os.path.exists(tss.executable()))
one = os.path.join(out, "one")
os.makedirs(one, exist_ok=True)
first = sorted(os.listdir(os.path.join(out, "t2")))[0]
subprocess.run(["cp", os.path.join(out, "t2", first), one], check=True)
data = os.environ.get("TSS_DATA", "/mnt/raid/work/tss_data")
import shutil  # noqa: E402
import time  # noqa: E402
works = []
for extra in ("", "--no-stalling"):   # TotalSpineSeg's pools stalled on a box with the default (spine171h-data)
    os.environ["TSS_EXTRA"], os.environ["TSS_TIMEOUT"] = extra, "900"
    shutil.rmtree(os.path.join(out, "tss"), ignore_errors=True)
    t0 = time.time()
    try:
        tss.segment(one, os.path.join(out, "tss"), data, keep_only=["step2_output"], quiet=True, workers=2)
        print("VARIANT %r WORKED in %.0f s: %s" % (extra, time.time() - t0, os.listdir(os.path.join(out, "tss", "step2_output"))), flush=True)
        works.append(extra)
        break
    except Exception as e:
        print("VARIANT %r FAILED after %.0f s: %r" % (extra, time.time() - t0, e), flush=True)
print("tss_data:", subprocess.run(["du", "-sh", data], capture_output=True, text=True).stdout.strip())
if not works:
    sys.exit(1)
print("DATA CHECK PASSED with TSS_EXTRA=%r" % works[0])

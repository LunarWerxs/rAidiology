"""The CT size audit correlates log10(truth voxels + 1) for both groups, so the two printed r values are comparable.

Before the fix the 'positive matched' group used log10(tv) while the 'including empties' group used log10(tv + 1).
The script is run through its own command line in a scratch folder with made-up CSVs; the expected r is worked
out here from the same numbers.

    python -m pytest tools/test_ct_size_audit_log1p.py
"""
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "records" / "insights" / "evidence" / "verify" / "cases.reproduce" / "ct_size_audit.py"

# case id, truth voxels, mean error
CASES = [("s0", 0, 0.1), ("s1", 1, 0.2), ("s2", 10, 0.5), ("s3", 1000, 0.9), ("s4", 5, 0.4)]


def _write_inputs(root):
    (root / "work/records-10x/analysis/cases").mkdir(parents=True)
    (root / "work/eval/ct/segmenter-v130").mkdir(parents=True)
    with open(root / "work/records-10x/analysis/cases/case_means.csv", "w") as f:
        f.write("set,case_id,mean_error,n_runs,frac_wrong\n")
        for scan, tv, me in CASES:
            f.write("ct,%s|organ,%s,5,%s\n" % (scan, me, 1.0 if me >= 0.5 else 0.0))
    with open(root / "work/eval/ct/segmenter-v130/oof_fold0.csv", "w") as f:
        f.write("scan,structure,in_scope,truth_voxels,pred_voxels\n")
        for scan, tv, me in CASES:
            f.write("%s,organ,1,%d,1\n" % (scan, tv))


def _printed_r(out, name):
    m = re.search(re.escape(name) + r" n \d+ pearson r (\S+)", out)
    assert m, out
    return float(m.group(1))


def test_both_groups_correlate_log10_of_truth_voxels_plus_one(tmp_path):
    _write_inputs(tmp_path)
    done = subprocess.run([sys.executable, "-I", str(SCRIPT)], cwd=tmp_path, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr

    tv = np.array([c[1] for c in CASES], float)
    me = np.array([c[2] for c in CASES], float)
    pos = tv > 0
    want_pos = np.corrcoef(np.log10(tv[pos] + 1), me[pos])[0, 1]
    want_all = np.corrcoef(np.log10(tv + 1), me)[0, 1]
    assert abs(_printed_r(done.stdout, "positive matched") - want_pos) < 1e-5
    assert abs(_printed_r(done.stdout, "matched including empties, log1p") - want_all) < 1e-5

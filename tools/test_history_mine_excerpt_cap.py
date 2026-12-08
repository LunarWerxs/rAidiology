"""An excerpt never runs past its size cap: the line that would cross the cap is left out, not appended first.

Before the fix, excerpt() appended a line and only then compared the running size with the cap, so the last
line kept could push one session's excerpt past the 40 KB default by a whole line.

    python -m pytest tools/test_history_mine_excerpt_cap.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import history_mine  # noqa: E402


def test_excerpt_stops_before_the_line_that_would_cross_the_cap():
    # each kept line costs len(line) + 12 = 212 against the cap; 4 fit (848), a 5th would make 1060 > 1000
    lines = ["bench %03d " % i + "x" * (200 - len("bench 000 ")) for i in range(10)]
    body = "\n".join(json.dumps({"type": "user", "message": {"role": "user", "content": ln}}) for ln in lines)
    first, out, dropped, capped = history_mine.excerpt(body, 1000)
    assert capped is True
    assert len(out) == 4
    assert sum(len(o.split(": ", 1)[1]) + 12 for o in out) <= 1000

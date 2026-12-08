"""The next free idea id is past every number an id starts with, so a suffixed id like 152b keeps 152 taken.

Before the fix, next_free() read only all-digit ids, so with 152b and 151 in the ledger it answered 152 and
the next idea would reuse the number of an existing id.

    python -m pytest tools/test_ideas_check_next_free.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import ideas_check  # noqa: E402


def test_next_free_id_is_past_a_suffixed_id_number():
    rows = ideas_check.ids(['{"id": "151"}', '{"id": "152b"}'])
    assert ideas_check.next_free(rows) == 153

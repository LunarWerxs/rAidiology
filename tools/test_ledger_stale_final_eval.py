"""ledger_stale notices a changed final_eval.jsonl.

final_eval is a ledger kind whose reported numbers the ledger's database() reads, so a change to it
must trigger a rebuild. The held-out name rule used to skip it because "final" is a denied word.
Other denied names, such as a test-labels file, must still be skipped.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import records  # noqa: E402


def test_changed_final_eval_ledger_makes_the_database_stale(tmp_path):
    ledger_dir = tmp_path / "ledger"
    ledger_dir.mkdir()
    db = tmp_path / "ledger.db"
    db.write_bytes(b"old")
    old = os.path.getmtime(db) - 100
    os.utime(db, (old, old))

    (ledger_dir / "final_eval.jsonl").write_text("{}\n")
    assert records.ledger_stale(str(ledger_dir), str(db)) is True

    # a denied name that is not a ledger file read by the database stays out of the check
    (ledger_dir / "test_labels.jsonl").write_text("{}\n")
    os.utime(ledger_dir / "final_eval.jsonl", (old - 50, old - 50))
    assert records.ledger_stale(str(ledger_dir), str(db)) is False

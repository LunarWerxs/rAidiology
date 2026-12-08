"""Catalog every record family under records/ and the local work/ files, one entry per family, in records/index.json.

For each family the entry gives its path pattern, what it holds, the command that builds it, its files, its rows
(lines of JSONL, or rows per table of a SQLite file), its bytes, the fields seen in its rows, a content hash
(sha256 over the files' bytes in path order, so an unchanged record gives the same index), and whether it is
committed to git or stays local. The index has no timestamps and sorted keys, so a rebuild on unchanged records
gives the same bytes.

A denied name is never opened. Any folder or file whose name holds test, look, lungx, final or holdout is pruned
before it is read, so ledger/final_eval.jsonl and the test sets stay closed. A local family that is missing is
listed as missing, not as an error. --check reads nothing back but the files: it exits 1 when a committed family
lost a file that the previous index listed, or when a JSONL line (gz included) does not parse.

Usage:
    python tools/records_index.py              # write records/index.json
    python tools/records_index.py --markdown   # write it, and print the markdown table
    python tools/records_index.py --check      # write nothing; exit 1 on a missing committed file or a bad line
    python tools/records_index.py --selftest   # made-up records in a temp folder
"""
import argparse
import gzip
import hashlib
import json
import os
import shutil
import sqlite3
import tempfile
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# The contract's deny rule: a folder or file name with one of these is never opened.
DENY_WORDS = ("test", "look", "lungx", "final", "holdout")
# Extensions of the files that count as a record. Anything else in a family folder (a key, a weight file) is ignored.
EXTENSIONS = (".jsonl.gz", ".json.gz", ".txt.gz", ".jsonl", ".json", ".txt", ".md", ".sql", ".sqlite", ".db", ".npz")
SQLITE_EXTENSIONS = (".sqlite", ".db")
FIELD_SAMPLE = 5   # the first rows of each file whose keys make the family's fields
MAX_OBJECT_FIELDS = 30   # a JSON object with more keys than this is a map keyed by data, not a record

FAMILIES = (
    {"name": "ledger", "pattern": "ledger/<kind>.jsonl", "paths": ("ledger",), "recursive": False,
     "storage": "committed", "what": "One row per training or evaluation run, one file per kind of run.",
     "builder": "none: each trainer appends its own row as it runs"},
    {"name": "ideas", "pattern": "records/ideas/", "paths": ("records/ideas",), "recursive": True,
     "storage": "committed", "what": "The register of research ideas and what each one returned.",
     "builder": "python tools/ideas_register.py"},
    {"name": "incidents", "pattern": "records/incidents/", "paths": ("records/incidents",), "recursive": True,
     "storage": "committed", "what": "Failure signatures from the logs and failed ledger rows, each with its cause.",
     "builder": "python tools/incidents.py"},
    {"name": "curves", "pattern": "records/curves/<kind>.jsonl.gz", "paths": ("records/curves",), "recursive": True,
     "storage": "committed", "what": "Per-epoch training curves recovered from old logs.",
     "builder": "python tools/curves_backfill.py"},
    {"name": "cases", "pattern": "records/cases/", "paths": ("records/cases",), "recursive": True,
     "storage": "committed", "what": "The hard and flipping development cases per set, and their summary.",
     "builder": "python tools/case_ledger.py build"},
    {"name": "insights", "pattern": "records/insights/", "paths": ("records/insights",), "recursive": True,
     "storage": "committed", "what": "The insights register and the evidence file names it cites.",
     "builder": "python tools/insights.py add FILE (rows written by hand, then checked)"},
    {"name": "queues", "pattern": "records/queues/", "paths": ("records/queues",), "recursive": True,
     "storage": "committed", "what": "The queued work items and the queue index.",
     "builder": "not recorded here"},
    {"name": "audit", "pattern": "records/audit/", "paths": ("records/audit",), "recursive": True,
     "storage": "committed", "what": "Audit results: claim checks, refutation runs and the paper records they cite.",
     "builder": "not recorded here"},
    {"name": "hswarm", "pattern": "records/hswarm/", "paths": ("records/hswarm",), "recursive": True,
     "storage": "committed", "what": "Results from the cheap-model HSwarm runs.",
     "builder": "not recorded here"},
    {"name": "models", "pattern": "records/models/", "paths": ("records/models",), "recursive": True,
     "storage": "committed", "what": "Model cards and small model metadata (the weights are not in git).",
     "builder": "not recorded here"},
    {"name": "datasets", "pattern": "records/datasets/", "paths": ("records/datasets",), "recursive": True,
     "storage": "committed", "what": "The dataset decisions and the catalog as SQL text.",
     "builder": "python tools/dataset_catalog.py"},
    {"name": "provenance", "pattern": "records/provenance/", "paths": ("records/provenance",), "recursive": True,
     "storage": "committed", "what": "Provenance notes for the records (the key file is never read).",
     "builder": "not recorded here"},
    {"name": "work_cases", "pattern": "work/cases/<set>.npz", "paths": ("work/cases", "work/cases.sqlite"),
     "recursive": True, "storage": "local",
     "what": "Every development case of every run, one runs x cases matrix file per set (label, score, error), built "
             "on this PC; the SQLite staging file is kept only with build --sqlite.",
     "builder": "python tools/case_ledger.py build"},
    {"name": "work_records_db", "pattern": "work/records.db", "paths": ("work/records.db",), "recursive": False,
     "storage": "local", "what": "A local SQLite database of the records, for ad-hoc queries.",
     "builder": "not recorded here"},
)


def denied_name(name):
    """True when a folder or file name holds one of the contract's deny words."""
    lowered = name.lower()
    return any(word in lowered for word in DENY_WORDS)


def extension_of(name):
    """The record extension of a file name (longest match first), or None when it is not a record file."""
    lowered = name.lower()
    for ext in EXTENSIONS:
        if lowered.endswith(ext):
            return ext
    return None


def list_files(root, family):
    """The family's record files as sorted, repo-relative, forward-slash paths. Denied names are pruned before the
    walk goes into them, so nothing under them is ever listed or opened."""
    found = []
    for start in family["paths"]:
        top = os.path.join(root, *start.split("/"))
        if os.path.isfile(top):
            if not denied_name(os.path.basename(top)) and extension_of(top):
                found.append(start)
        elif os.path.isdir(top):
            for dirpath, dirnames, filenames in os.walk(top):
                dirnames[:] = [d for d in dirnames if not denied_name(d)] if family["recursive"] else []
                for name in filenames:
                    if denied_name(name) or extension_of(name) is None:
                        continue
                    found.append(os.path.relpath(os.path.join(dirpath, name), root).replace(os.sep, "/"))
    return sorted(set(found))


def sqlite_tables(path):
    """Read-only: {table: (row count, sorted column names)} for every user table in a SQLite file."""
    uri = Path(os.path.abspath(path)).as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        names = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name")]
        tables = {}
        for name in names:
            if name.startswith("sqlite_"):
                continue
            quoted = '"%s"' % name.replace('"', '""')
            count = conn.execute("SELECT COUNT(*) FROM " + quoted).fetchone()[0]
            cols = sorted(r[1] for r in conn.execute("PRAGMA table_info(%s)" % quoted))
            tables[name] = (count, cols)
        return tables
    finally:
        conn.close()


def text_rows(rel, base_ext, text, notes):
    """Count the rows of one decoded text file. Returns (rows, sorted field names, bad line count)."""
    if base_ext == ".jsonl":
        rows, fields, bad, sampled = 0, set(), 0, 0
        for number, line in enumerate(text.splitlines(), 1):
            if not line.strip():
                continue
            rows += 1
            try:
                obj = json.loads(line)
            except ValueError:
                bad += 1
                notes.append("%s line %d does not parse" % (rel, number))
                continue
            if isinstance(obj, dict) and sampled < FIELD_SAMPLE:
                fields |= set(obj)
                sampled += 1
        return rows, sorted(fields), bad
    if base_ext == ".json":
        try:
            obj = json.loads(text)
        except ValueError:
            return None, [], 0
        if isinstance(obj, list):
            first = next((item for item in obj[:FIELD_SAMPLE] if isinstance(item, dict)), {})
            return len(obj), sorted(first), 0
        # An object with many keys is a map keyed by data (records/ideas/categories.json: one key per idea id), so
        # its keys are not fields.
        return 1, sorted(obj) if isinstance(obj, dict) and len(obj) <= MAX_OBJECT_FIELDS else [], 0
    return text.count("\n") + (1 if text and not text.endswith("\n") else 0), [], 0


def family_entry(root, family):
    """The index entry for one family, and the notes on any line or file that does not parse."""
    entry = {"name": family["name"], "pattern": family["pattern"], "what": family["what"],
             "builder": family["builder"], "storage": family["storage"], "files": [], "rows": 0, "bytes": 0,
             "fields": [], "bad_lines": 0, "sha256": None, "status": "missing"}
    notes = []
    files = list_files(root, family)
    if not files:
        return entry, notes
    digest = hashlib.sha256()
    total, rows, fields, bad = 0, 0, set(), 0
    table_rows, table_fields, sqlite_seen = {}, {}, False
    for rel in files:
        ext = extension_of(rel)
        path = os.path.join(root, *rel.split("/"))
        if ext in SQLITE_EXTENSIONS or ext == ".npz":     # binary stores: hashed in chunks, never held whole
            with open(path, "rb") as handle:
                for chunk in iter(lambda: handle.read(1 << 22), b""):
                    digest.update(chunk)
                    total += len(chunk)
        else:
            with open(path, "rb") as handle:
                data = handle.read()
            digest.update(data)
            total += len(data)
        if ext == ".npz":
            # a case matrix file (tools/case_ledger.py): its rows are its cases, its fields its array names
            import numpy as np
            try:
                with np.load(path, allow_pickle=False) as z:
                    fields |= set(z.files)
                    rows += len(z["case_id"]) if "case_id" in z.files else 0
            except (OSError, ValueError) as err:
                bad += 1
                notes.append("%s does not open as npz (%s)" % (rel, err))
            continue
        if ext in SQLITE_EXTENSIONS:
            sqlite_seen = True
            try:
                tables = sqlite_tables(os.path.join(root, *rel.split("/")))
            except sqlite3.Error as err:
                bad += 1
                notes.append("%s is not a readable SQLite file (%s)" % (rel, err))
                continue
            for name, (count, cols) in tables.items():
                table_rows[name] = table_rows.get(name, 0) + count
                table_fields[name] = sorted(set(table_fields.get(name, [])) | set(cols))
            continue
        if ext.endswith(".gz"):
            try:
                data = gzip.decompress(data)
            except (OSError, EOFError) as err:
                bad += 1
                notes.append("%s does not open as gzip (%s)" % (rel, err))
                continue
        text = data.decode("utf-8", errors="replace")
        file_rows, file_fields, file_bad = text_rows(rel, ext[:-3] if ext.endswith(".gz") else ext, text, notes)
        rows += file_rows or 0
        fields |= set(file_fields)
        bad += file_bad
    entry.update({"status": "present", "files": files, "bytes": total, "bad_lines": bad,
                  "sha256": digest.hexdigest()})
    if sqlite_seen:
        entry["rows"] = dict(sorted(table_rows.items()))
        entry["fields"] = {name: table_fields[name] for name in sorted(table_fields)}
    else:
        entry["rows"] = rows
        entry["fields"] = sorted(fields)
    return entry, notes


def build(root):
    """Return (the index, the notes on lines and files that do not parse)."""
    families, notes = {}, []
    for family in FAMILIES:
        entry, family_notes = family_entry(root, family)
        families[family["name"]] = entry
        notes += family_notes
    return {"families": families}, notes


def index_path(root):
    """The index file under root."""
    return os.path.join(root, "records", "index.json")


def read_previous(root):
    """The index written last time, or None when there is none or it does not parse."""
    path = index_path(root)
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except ValueError:
        return None


def write_index(index, root):
    """Write the index with sorted keys and LF line endings."""
    path = index_path(root)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(index, indent=2, sort_keys=True, ensure_ascii=False) + "\n")


def lost_files(previous, index):
    """Problems: a committed family's file that the previous index listed and the disk no longer has."""
    if not isinstance(previous, dict) or not isinstance(previous.get("families"), dict):
        return []
    problems = []
    now = index["families"]
    for name, old in sorted(previous["families"].items()):
        if not isinstance(old, dict) or old.get("storage") != "committed":
            continue
        present = set(now[name]["files"]) if name in now else set()
        for rel in old.get("files", []):
            if rel not in present:
                problems.append("%s: committed file %s is missing" % (name, rel))
    return problems


def cell(rows):
    """A rows value for the markdown table: a number, or 'table n' pairs for a SQLite file."""
    if isinstance(rows, dict):
        return "; ".join("%s %d" % (name, count) for name, count in rows.items()) or "-"
    return str(rows)


def markdown(index):
    """A table of the families, then each family's fields and builder."""
    entries = index["families"].values()
    lines = ["| family | storage | status | files | rows | bytes | sha256 | pattern |",
             "|---|---|---|---|---|---|---|---|"]
    for e in entries:
        digest = e["sha256"][:12] if e["sha256"] else "-"
        lines.append("| %s | %s | %s | %d | %s | %d | %s | `%s` |" % (
            e["name"], e["storage"], e["status"], len(e["files"]), cell(e["rows"]), e["bytes"], digest, e["pattern"]))
    lines.append("")
    for e in entries:
        fields = e["fields"]
        if isinstance(fields, dict):
            shown = "; ".join("%s: %s" % (name, ", ".join(cols)) for name, cols in fields.items()) or "-"
        else:
            shown = ", ".join(fields) or "-"
        lines += ["### %s" % e["name"], "", e["what"], "", "- Builder: %s" % e["builder"],
                  "- Fields: %s" % shown, ""]
    return "\n".join(lines) + "\n"


def check_problems(root, previous, index, notes):
    """Every problem the check finds: unparsable lines and files that the last index listed and are now gone."""
    return notes + lost_files(previous, index)


def selftest():
    """Build made-up records in a temp folder and check the families, the denied-name rule, the gz and SQLite
    reads, determinism, and that --check catches a lost committed file and a bad line."""
    root = tempfile.mkdtemp(prefix="rindex_")

    def put(rel, data):
        path = os.path.join(root, *rel.split("/"))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if isinstance(data, bytes):
            with open(path, "wb") as handle:
                handle.write(data)
        else:
            with open(path, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(data)

    put("ledger/alpha.jsonl", '{"ok": 1, "seconds": 5}\n{"ok": 0, "seconds": 30, "kind": "x"}\n')
    put("ledger/final_eval.jsonl", "this is not JSON {{\n")          # denied: must never be opened
    put("records/ideas/ideas.jsonl", '{"id": 1, "title": "a", "category": "c"}\n'
                                     '{"id": 2, "title": "b", "category": "c"}\n')
    put("records/cases/summary.json", '{"sets": 2}\n')
    put("records/cases/test_split.jsonl", "not json at all\n")   # denied: pruned by name
    put("records/curves/loss.jsonl.gz", gzip.compress(b'{"epoch": 1}\n{"epoch": 2}\n'))
    put("records/insights/insights.jsonl", '{"id": "INS-ideas_process-a"}\n')
    put("records/provenance/secret.key", "SECRET-VALUE\n")
    put("records/provenance/README.md", "text\n")
    put("records/models/card.json", '{"name": "x"}\n')
    put("records/models/weights.pt", b"\x00binary")
    os.makedirs(os.path.join(root, "work"), exist_ok=True)
    conn = sqlite3.connect(os.path.join(root, "work", "records.db"))
    conn.execute("CREATE TABLE t1 (a, b)")
    conn.executemany("INSERT INTO t1 VALUES (?, ?)", [(1, 2), (3, 4)])
    conn.execute("CREATE TABLE t2 (c)")
    conn.commit()
    conn.close()

    index, notes = build(root)
    fams = index["families"]
    assert notes == [], notes
    assert fams["ledger"]["files"] == ["ledger/alpha.jsonl"] and fams["ledger"]["rows"] == 2, fams["ledger"]
    assert fams["ledger"]["fields"] == ["kind", "ok", "seconds"], fams["ledger"]["fields"]
    assert fams["ideas"]["fields"] == ["category", "id", "title"], fams["ideas"]
    assert fams["curves"]["rows"] == 2 and fams["curves"]["files"] == ["records/curves/loss.jsonl.gz"], fams["curves"]
    assert fams["provenance"]["files"] == ["records/provenance/README.md"], fams["provenance"]
    assert fams["models"]["files"] == ["records/models/card.json"], fams["models"]
    assert fams["work_records_db"]["rows"] == {"t1": 2, "t2": 0}, fams["work_records_db"]
    assert fams["work_records_db"]["fields"] == {"t1": ["a", "b"], "t2": ["c"]}, fams["work_records_db"]
    assert fams["work_cases"]["status"] == "missing" and fams["work_cases"]["rows"] == 0, fams["work_cases"]
    import numpy as np                       # a case matrix file: its rows are its cases, its fields its arrays
    os.makedirs(os.path.join(root, "work", "cases"), exist_ok=True)
    np.savez_compressed(os.path.join(root, "work", "cases", "xray.d.npz"), case_id=np.array(["a", "b", "c"]),
                        score=np.zeros((2, 3), np.float32))
    cases = build(root)[0]["families"]["work_cases"]
    assert cases["status"] == "present" and cases["rows"] == 3 and cases["fields"] == ["case_id", "score"], cases
    shutil.rmtree(os.path.join(root, "work", "cases"))
    everything = json.dumps(index)
    assert "final_eval" not in everything and "test_split" not in everything and "secret.key" not in everything
    assert json.dumps(build(root)[0], sort_keys=True) == json.dumps(index, sort_keys=True), "not deterministic"

    assert main(["--markdown", "--root", root]) == 0
    assert main(["--check", "--root", root]) == 0, "a clean tree must pass --check"
    put("records/ideas/ideas.jsonl", '{"id": 1, "title": "a", "category": "c"}\nnot json\n')
    assert main(["--check", "--root", root]) == 1, "a bad JSONL line must fail --check"
    put("records/ideas/ideas.jsonl", '{"id": 1, "title": "a", "category": "c"}\n')
    assert main(["--root", root]) == 0
    os.remove(os.path.join(root, "records", "cases", "summary.json"))
    assert main(["--check", "--root", root]) == 1, "a lost committed file must fail --check"
    print("selftest ok: %d families (%d present), denied names pruned, gz and SQLite read, --check catches a lost "
          "file and a bad line" % (len(fams), sum(1 for e in fams.values() if e["status"] == "present")))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="Catalog the record families under records/ and work/ into "
                                             "records/index.json.")
    ap.add_argument("--markdown", action="store_true", help="also print the markdown table")
    ap.add_argument("--check", action="store_true", help="write nothing; exit 1 on a lost committed file or a bad line")
    ap.add_argument("--root", default=ROOT, help="repository root (the selftest points it at a temp folder)")
    ap.add_argument("--selftest", action="store_true", help="run on made-up records in a temp folder")
    args = ap.parse_args(argv)
    if args.selftest:
        return selftest()
    previous = read_previous(args.root)
    index, notes = build(args.root)
    if args.check:
        problems = check_problems(args.root, previous, index, notes)
        if problems:
            print("check failed: %d problem(s)" % len(problems))
            for problem in problems:
                print("  " + problem)
            return 1
        print("check ok: %d families" % len(index["families"]))
        return 0
    write_index(index, args.root)
    present = sum(1 for e in index["families"].values() if e["status"] == "present")
    print("wrote %s: %d families present, %d missing" % (index_path(args.root), present,
                                                       len(index["families"]) - present))
    for note in notes:
        print("  note: " + note)
    if args.markdown:
        print(markdown(index), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

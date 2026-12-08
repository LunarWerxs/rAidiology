"""Keep the insights register: one row per finding that the records support, in records/insights/insights.jsonl.

A row says what the records show (the statement and its numbers), how it was checked (an evidence script under
records/insights/evidence/ and the command that reruns it), what to do about it (the action), and where it stands
(the status, with a dated history). ``render`` writes the same rows as markdown for the CrAInium copy, grouped by
category and then by modality. The tool reads and writes only the register. It checks that each evidence script
exists, but it never runs or opens the script, and it never opens the records a row cites.

Usage:
    python tools/insights.py add rows.json                 # append rows; refuses a duplicate id unless --replace
    python tools/insights.py list [--status S] [--category C] [--modality M] [--kind K]
    python tools/insights.py show INS-ideas_process-slug
    python tools/insights.py set-status ID STATUS --note TEXT
    python tools/insights.py check                         # schema, unique ids, evidence scripts, statuses
    python tools/insights.py render [--out FILE]           # markdown for CrAInium
    python tools/insights.py --selftest                    # made-up rows in a temp folder
"""
import argparse
import datetime as dt
import json
import os
import re
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVIDENCE_DIR = "records/insights/evidence/"
CATEGORIES = ("training_dynamics", "hyperparameters", "case_difficulty", "label_quality", "ensembling",
              "ideas_process", "failures_reliability", "compute_time", "measurement_validity", "data_coverage")
MODALITIES = ("xray", "chest_xray", "ct", "lung", "spine_mri", "spine_xray", "mammo", "all")
KINDS = ("pattern", "anomaly", "opportunity", "risk", "label_suspect", "dead_end")
CONFIDENCE = ("high", "medium", "low")
ACTION_KINDS = ("free_now", "next_round_idea", "tooling_fix", "data_fix", "watch", "none")
STATUSES = ("open", "acting", "done", "refuted", "superseded")
ROW_KEYS = ("id", "created", "category", "modality", "kind", "title", "statement", "numbers", "evidence",
            "confidence", "verification", "action", "status", "history")
ENUM_FIELDS = (("category", CATEGORIES), ("modality", MODALITIES), ("kind", KINDS),
               ("confidence", CONFIDENCE), ("status", STATUSES))
ID_PATTERN = re.compile(r"^INS-[a-z_]+-[a-z0-9][a-z0-9-]*$")
DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def register_path(root):
    """The register file under root."""
    return os.path.join(root, "records", "insights", "insights.jsonl")


def is_date(value):
    """True when the value is a real ISO date such as 2026-10-14."""
    if not isinstance(value, str) or not DATE_PATTERN.match(value):
        return False
    try:
        dt.date.fromisoformat(value)
    except ValueError:
        return False
    return True


def keys_problems(label, name, value, keys):
    """Problems with a nested object: it must be a dict holding exactly the given keys."""
    if not isinstance(value, dict):
        return ["%s: %s must be an object" % (label, name)]
    out = ["%s: %s is missing %s" % (label, name, key) for key in keys if key not in value]
    out += ["%s: %s has unknown key %s" % (label, name, key) for key in sorted(value) if key not in keys]
    return out


def evidence_problems(label, evidence, root):
    """Problems with the evidence object: the script must sit under the evidence folder and exist."""
    out = keys_problems(label, "evidence", evidence, ("script", "command", "sources"))
    if out:
        return out
    script = evidence["script"]
    if not isinstance(script, str) or not script.startswith(EVIDENCE_DIR) or ".." in script.split("/"):
        out.append("%s: evidence script must sit under %s" % (label, EVIDENCE_DIR))
    elif not os.path.isfile(os.path.join(root, *script.split("/"))):
        out.append("%s: evidence script %s does not exist" % (label, script))
    if not isinstance(evidence["command"], str) or not evidence["command"].strip():
        out.append("%s: evidence command must be non-empty text" % label)
    if not isinstance(evidence["sources"], list) or not all(isinstance(s, str) for s in evidence["sources"]):
        out.append("%s: evidence sources must be a list of paths" % label)
    return out


def action_problems(label, action):
    """Problems with the action object: a legal kind, text and a list of idea ids."""
    out = keys_problems(label, "action", action, ("kind", "text", "idea_ids"))
    if out:
        return out
    if action["kind"] not in ACTION_KINDS:
        out.append("%s: action kind %r is not one of %s" % (label, action["kind"], ", ".join(ACTION_KINDS)))
    if not isinstance(action["text"], str):
        out.append("%s: action text must be text" % label)
    if not isinstance(action["idea_ids"], list) or not all(isinstance(i, str) for i in action["idea_ids"]):
        out.append("%s: action idea_ids must be a list of ids" % label)
    return out


def verification_problems(label, verification):
    """Problems with the verification object: a reproduced flag, the verdicts by lens, and notes."""
    out = keys_problems(label, "verification", verification, ("reproduced", "verdicts", "notes"))
    if out:
        return out
    if not isinstance(verification["reproduced"], bool):
        out.append("%s: verification reproduced must be true or false" % label)
    verdicts = verification["verdicts"]
    if not isinstance(verdicts, dict) or not all(isinstance(v, str) for v in verdicts.values()):
        out.append("%s: verification verdicts must map each lens to a verdict" % label)
    if not isinstance(verification["notes"], str):
        out.append("%s: verification notes must be text" % label)
    return out


def history_problems(label, history):
    """Problems with the history list: each entry has a date, a legal status and a note."""
    if not isinstance(history, list):
        return ["%s: history must be a list" % label]
    out = []
    for entry in history:
        if not isinstance(entry, dict) or set(entry) != {"at", "status", "note"}:
            out.append("%s: each history entry needs exactly at, status and note" % label)
        elif not is_date(entry["at"]) or entry["status"] not in STATUSES or not isinstance(entry["note"], str):
            out.append("%s: history entry %r is malformed" % (label, entry))
    return out


def problems_of(row, root):
    """Return the problems with one register row: an empty list when the row is valid."""
    if not isinstance(row, dict):
        return ["a row is not a JSON object"]
    rid = row.get("id")
    label = rid if isinstance(rid, str) else "<no id>"
    out = ["%s: missing key %s" % (label, key) for key in ROW_KEYS if key not in row]
    out += ["%s: unknown key %s" % (label, key) for key in sorted(row) if key not in ROW_KEYS]
    if not isinstance(rid, str) or not ID_PATTERN.match(rid):
        out.append("%s: id must look like INS-<category>-<slug>" % label)
    elif row.get("category") in CATEGORIES and not rid.startswith("INS-%s-" % row["category"]):
        out.append("%s: id must start with INS-%s-" % (label, row["category"]))
    for key, allowed in ENUM_FIELDS:
        if key in row and row[key] not in allowed:
            out.append("%s: %s %r is not one of %s" % (label, key, row[key], ", ".join(allowed)))
    if "created" in row and not is_date(row["created"]):
        out.append("%s: created must be an ISO date" % label)
    for key in ("title", "statement"):
        if key in row and not (isinstance(row[key], str) and row[key].strip()):
            out.append("%s: %s must be non-empty text" % (label, key))
    if "numbers" in row and not isinstance(row["numbers"], dict):
        out.append("%s: numbers must be an object" % label)
    if "evidence" in row:
        out += evidence_problems(label, row["evidence"], root)
    if "verification" in row:
        out += verification_problems(label, row["verification"])
    if "action" in row:
        out += action_problems(label, row["action"])
    if "history" in row:
        out += history_problems(label, row["history"])
    return out


def load(root):
    """Read the register and return (rows, problems). A line that is not JSON is a problem, not a crash."""
    rows, problems = [], []
    path = register_path(root)
    if not os.path.isfile(path):
        return rows, problems
    with open(path, encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as err:
                problems.append("line %d: not JSON (%s)" % (number, err.msg))
    return rows, problems


def write(rows, root):
    """Write the rows sorted by id, one JSON object per line with sorted keys and LF line endings."""
    path = register_path(root)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        for row in sorted(rows, key=lambda r: r["id"]):
            handle.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")


def check_rows(rows, root):
    """Return every problem in the rows: the schema of each, and any id that appears twice."""
    problems = []
    for row in rows:
        problems += problems_of(row, root)
    seen = set()
    for row in rows:
        rid = row.get("id") if isinstance(row, dict) else None
        if rid in seen:
            problems.append("%s: id appears more than once" % rid)
        seen.add(rid)
    return problems


def show_problems(problems):
    """Print each problem on its own line."""
    for problem in problems:
        print("  " + problem)


def cmd_add(args):
    """Append the rows in the JSON file. Nothing is written unless every row is valid and no id clashes."""
    with open(args.file, encoding="utf-8") as handle:
        incoming = json.load(handle)
    if isinstance(incoming, dict):
        incoming = [incoming]
    if not isinstance(incoming, list):
        print("add: %s must hold a JSON array of rows" % args.file)
        return 1
    rows, problems = load(args.root)
    if problems:
        print("add: the register has problems, fix them first (run check)")
        show_problems(problems)
        return 1
    by_id = {row["id"]: row for row in rows}
    errors = check_rows(incoming, args.root)
    replaced = 0
    for row in incoming:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str):
            continue
        if row["id"] in by_id and not args.replace:
            errors.append("%s: already in the register (use --replace to overwrite it)" % row["id"])
        elif row["id"] in by_id:
            replaced += 1
    if errors:
        print("add: nothing written, %d problem(s)" % len(errors))
        show_problems(errors)
        return 1
    for row in incoming:
        by_id[row["id"]] = row
    write(list(by_id.values()), args.root)
    print("added %d row(s), replaced %d; the register now holds %d" % (len(incoming), replaced, len(by_id)))
    return 0


def cmd_list(args):
    """Print a short table of the rows that match the filters."""
    rows, problems = load(args.root)
    if problems:
        show_problems(problems)
        return 1
    picked = [r for r in sorted(rows, key=lambda r: r["id"])
              if (not args.status or r["status"] == args.status)
              and (not args.category or r["category"] == args.category)
              and (not args.modality or r["modality"] == args.modality)
              and (not args.kind or r["kind"] == args.kind)]
    print("%-44s %-10s %-20s %-13s %-14s %s" % ("id", "status", "category", "modality", "kind", "title"))
    for row in picked:
        print("%-44s %-10s %-20s %-13s %-14s %s" % (row["id"], row["status"], row["category"], row["modality"],
                                                    row["kind"], row["title"][:60]))
    print("%d of %d row(s)" % (len(picked), len(rows)))
    return 0


def find(rows, rid):
    """The row with this id, or None."""
    for row in rows:
        if row.get("id") == rid:
            return row
    return None


def cmd_show(args):
    """Print one row in full."""
    rows, problems = load(args.root)
    if problems:
        show_problems(problems)
        return 1
    row = find(rows, args.id)
    if row is None:
        print("show: no row %s" % args.id)
        return 1
    print(json.dumps(row, indent=2, sort_keys=True, ensure_ascii=False))
    return 0


def cmd_set_status(args):
    """Set the status and append a dated history entry with the note."""
    rows, problems = load(args.root)
    if problems:
        show_problems(problems)
        return 1
    row = find(rows, args.id)
    if row is None:
        print("set-status: no row %s" % args.id)
        return 1
    row["status"] = args.status
    row["history"].append({"at": dt.date.today().isoformat(), "status": args.status, "note": args.note})
    errors = problems_of(row, args.root)
    if errors:
        print("set-status: nothing written, %d problem(s)" % len(errors))
        show_problems(errors)
        return 1
    write(rows, args.root)
    print("%s is now %s" % (args.id, args.status))
    return 0


def cmd_check(args):
    """Check the whole register: schema, unique ids, evidence scripts and statuses. Exit 1 on any problem."""
    rows, problems = load(args.root)
    problems += check_rows(rows, args.root)
    if problems:
        print("check failed: %d problem(s)" % len(problems))
        show_problems(problems)
        return 1
    print("check ok: %d row(s), each evidence script present" % len(rows))
    return 0


def insight_lines(row):
    """The markdown block for one insight."""
    lines = ["#### %s" % row["title"], "", row["statement"], ""]
    if row["numbers"]:
        lines.append("Numbers:")
        for key in sorted(row["numbers"]):
            value = row["numbers"][key]
            text = value if isinstance(value, str) else json.dumps(value, sort_keys=True, ensure_ascii=False)
            lines.append("- %s: %s" % (key, text))
        lines.append("")
    lines.append("- Status: %s (confidence %s, kind %s)" % (row["status"], row["confidence"], row["kind"]))
    lines.append("- Action (%s): %s" % (row["action"]["kind"], row["action"]["text"]))
    if row["action"]["idea_ids"]:
        lines.append("- Ideas: %s" % ", ".join(row["action"]["idea_ids"]))
    lines.append("- Evidence: `%s` (script `%s`)" % (row["evidence"]["command"], row["evidence"]["script"]))
    lines.append("")
    return lines


def render(rows):
    """Markdown for the rows, grouped by category (in schema order), then by modality."""
    lines = ["# Insights register", "", "%d insights. Generated by tools/insights.py render." % len(rows), ""]
    groups = {}
    for row in rows:
        groups.setdefault(row["category"], {}).setdefault(row["modality"], []).append(row)
    for category in CATEGORIES:
        if category not in groups:
            continue
        lines += ["## %s" % category, ""]
        for modality in MODALITIES:
            picked = groups[category].get(modality)
            if not picked:
                continue
            lines += ["### %s" % modality, ""]
            for row in sorted(picked, key=lambda r: r["id"]):
                lines += insight_lines(row)
    return "\n".join(lines) + "\n"


def cmd_render(args):
    """Write the markdown copy of the register to --out, or print it when no --out is given."""
    rows, problems = load(args.root)
    problems += check_rows(rows, args.root)
    if problems:
        print("render: fix the register first (run check)")
        show_problems(problems)
        return 1
    text = render(rows)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        print("wrote %d insight(s) to %s" % (len(rows), args.out))
    else:
        print(text, end="")
    return 0


def make_row(modality, category, title, slug, script="records/insights/evidence/gap_check.py"):
    """A made-up valid row for the selftest."""
    return {"id": "INS-%s-%s" % (category, slug), "created": "2026-10-14", "category": category,
            "modality": modality, "kind": "pattern", "title": title,
            "statement": "A made-up statement about %s." % title.lower(), "numbers": {"n": 12, "rate": 0.25},
            "evidence": {"script": script, "command": "python %s" % script,
                         "sources": ["records/ideas/ideas.jsonl"]},
            "confidence": "medium", "verification": {"reproduced": True, "verdicts": {"lens_a": "holds"},
                                                     "notes": ""},
            "action": {"kind": "watch", "text": "Watch it next round.", "idea_ids": []},
            "status": "open", "history": []}


def write_json(path, value):
    """Write a JSON value with LF line endings."""
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)


def selftest():
    """Run add, the duplicate refusal, --replace, set-status, check, list, show and render on made-up rows in a temp folder."""
    root = tempfile.mkdtemp(prefix="insights_")
    evidence = os.path.join(root, "records", "insights", "evidence")
    os.makedirs(evidence)
    with open(os.path.join(evidence, "gap_check.py"), "w", encoding="utf-8", newline="\n") as handle:
        handle.write("print('gap check')\n")
    register = register_path(root)
    batch = os.path.join(root, "batch.json")
    rows = [make_row("ct", "training_dynamics", "Loss flattens early", "loss-flat"),
            make_row("all", "ideas_process", "Queued ideas wait longest", "queue-wait"),
            make_row("xray", "training_dynamics", "Xray loss is noisy", "xray-noisy")]
    write_json(batch, rows)

    assert main(["add", batch, "--root", root]) == 0
    with open(register, encoding="utf-8") as handle:
        text = handle.read()
    lines = text.splitlines()
    ids = [json.loads(line)["id"] for line in lines]
    assert ids == sorted(ids) and len(ids) == 3, ids
    assert all(list(json.loads(line)) == sorted(json.loads(line)) for line in lines)
    assert "\r" not in text and text.endswith("\n")

    dup = os.path.join(root, "dup.json")
    write_json(dup, [make_row("ct", "training_dynamics", "Loss flattens (revised)", "loss-flat")])
    assert main(["add", dup, "--root", root]) == 1
    with open(register, encoding="utf-8") as handle:
        assert handle.read() == text, "a refused add must not change the register"
    assert main(["add", dup, "--replace", "--root", root]) == 0
    rows_now, problems = load(root)
    assert not problems and find(rows_now, "INS-training_dynamics-loss-flat")["title"] == "Loss flattens (revised)"

    rid = "INS-training_dynamics-loss-flat"
    assert main(["set-status", rid, "done", "--note", "acted on in round 12", "--root", root]) == 0
    row = find(load(root)[0], rid)
    assert row["status"] == "done" and row["history"] == [
        {"at": dt.date.today().isoformat(), "status": "done", "note": "acted on in round 12"}], row["history"]

    assert main(["check", "--root", root]) == 0
    assert main(["list", "--status", "done", "--root", root]) == 0
    assert main(["show", rid, "--root", root]) == 0

    out = os.path.join(root, "crainium.md")
    assert main(["render", "--out", out, "--root", root]) == 0
    with open(out, encoding="utf-8") as handle:
        rendered = handle.read()
    place = {}
    category = modality = None
    for line in rendered.splitlines():
        if line.startswith("## "):
            category = line[3:]
        elif line.startswith("### "):
            modality = line[4:]
        elif line.startswith("#### "):
            place[line[5:]] = (category, modality)
    assert place == {"Loss flattens (revised)": ("training_dynamics", "ct"),
                     "Queued ideas wait longest": ("ideas_process", "all"),
                     "Xray loss is noisy": ("training_dynamics", "xray")}, place
    assert rendered.index("## training_dynamics") < rendered.index("## ideas_process"), rendered

    rows_now, _ = load(root)
    rows_now[0]["status"] = "bogus"
    write(rows_now, root)
    assert main(["check", "--root", root]) == 1, "a bad status must fail check"
    rows_now[0]["status"] = "open"
    write(rows_now, root)

    gone = os.path.join(root, "gone.json")
    write_json(gone, [make_row("ct", "compute_time", "Missing script", "no-script",
                               script="records/insights/evidence/not_there.py")])
    assert main(["add", gone, "--root", root]) == 1, "a missing evidence script must refuse the add"
    assert main(["check", "--root", root]) == 0
    print("selftest ok: add, duplicate refusal, --replace, set-status history, check, list, show and render grouping")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="The insights register (records/insights/insights.jsonl) and its "
                                             "markdown copy for CrAInium.")
    ap.add_argument("--selftest", action="store_true", help="run on made-up rows in a temp folder")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--root", default=ROOT, help="repository root (the selftest points it at a temp folder)")
    sub = ap.add_subparsers(dest="cmd")
    p = sub.add_parser("add", parents=[common], help="append the rows in a JSON array file")
    p.add_argument("file", help="JSON array of insight rows (one object is also accepted)")
    p.add_argument("--replace", action="store_true", help="overwrite rows whose id is already in the register")
    p = sub.add_parser("list", parents=[common], help="a short table of the rows")
    p.add_argument("--status", choices=STATUSES)
    p.add_argument("--category", choices=CATEGORIES)
    p.add_argument("--modality", choices=MODALITIES)
    p.add_argument("--kind", choices=KINDS)
    p = sub.add_parser("show", parents=[common], help="print one row in full")
    p.add_argument("id")
    p = sub.add_parser("set-status", parents=[common], help="set a row's status and add a dated history note")
    p.add_argument("id")
    p.add_argument("status", choices=STATUSES)
    p.add_argument("--note", required=True, help="why the status changed")
    sub.add_parser("check", parents=[common], help="check the schema, unique ids, evidence scripts and statuses")
    p = sub.add_parser("render", parents=[common], help="write the markdown copy grouped by category and modality")
    p.add_argument("--out", help="file to write (default: print to stdout)")
    args = ap.parse_args(argv)
    if args.selftest:
        return selftest()
    if not args.cmd:
        ap.error("give a command (add, list, show, set-status, check, render) or --selftest")
    commands = {"add": cmd_add, "list": cmd_list, "show": cmd_show, "set-status": cmd_set_status,
                "check": cmd_check, "render": cmd_render}
    return commands[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())

"""Write one format-3 row per idea into records/ideas/ideas.jsonl: what each idea predicted, what it got, its verdict,
its stage, and the card seconds the ledger spent on it. The file is rebuilt whole on every run, and no source is written.

Sources, and the field each one fills:
- docs/efficiency/README.md in the CrAInium: the table row (title from the bold name, verdict and interval from the status cell), and
  the "### <Line>: ... (idea N, ...)" heading (line, and the moonshot word in its section).
- docs/efficiency/PREDICTIONS.md in the CrAInium: the table row (bar date, measure, point, 80% range, chance, result, judged date).
- work/round-*/stage1/README.md: "<id> stage 1 PASSED" and "<id> KILLED" lines, which set the stage and the verdict
  when the README status cell says nothing more.
- ledger/*.jsonl: card_s, the sum of `seconds` minus `numbers.card_wait_s` over the ledger rows given to each idea.
  Each row goes to at most one idea, in this order: training rows (name says train, coarse, phase or teacher) before
  judging, grading and compare rows; within a class, a row that names "idea <id>" first, then a row whose run name
  carries a version (v116) or a quoted run name that the idea's README table row quotes, then the same from the
  idea's section body. A row whose name has no run name and no "idea <id>" stays unclaimed. Null when no row goes to
  an idea. Ledger files whose name holds a test-set word (test, look, lungx, final, holdout) are never opened.
- records/ideas/categories.json, if present: {"<id>": ["data", ...]}. Otherwise categories is [].

A field no source states is null, never guessed. ledger_ideas.py is imported for its cell splitter and its plain-text
helper; it is not changed. Every text field passes a redaction (secret-looking key=value pairs, 32+ base64/hex runs).

Usage: python tools/ideas_register.py [--out records/ideas/ideas.jsonl] [--check]
       python tools/ideas_register.py --mismatches
       python tools/ideas_register.py --selftest

--check also prints every id or row it could not parse, and every status whose verdict it could not name.
--mismatches prints every idea whose stage_reached and verdict disagree, with its README line, and writes nothing.
The build prints the count of ideas with card time before (the file already on disk) and after this run.
"""
import argparse
import glob
import io
import json
import os
import re
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ledger_ideas import cells, plain  # noqa: E402
import screen_record  # noqa: E402  (the one reader of the screen record: a screen result is a stage of its own)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from core.crainium import doc_path  # noqa: E402
STAGE1 = os.path.join(ROOT, "work", "round-*", "stage1", "README.md")
LEDGER = os.path.join(ROOT, "ledger", "*.jsonl")
CATEGORIES = os.path.join(ROOT, "records", "ideas", "categories.json")
OUT = os.path.join(ROOT, "records", "ideas", "ideas.jsonl")
TEST_WORDS_RE = re.compile(r"test|look|lungx|final|holdout", re.I)

NUM = r"[-+]?\d+(?:\.\d+)?"
RANGE_RE = re.compile(r"(%s)\s+to\s+(%s)" % (NUM, NUM))
ID_ROW_RE = re.compile(r"\| (\d+[a-z]*) \|")
HEAD_IDEA_RE = re.compile(r"\bidea (\d+[a-z]*)\b")
MENTION_RE = re.compile(r"\bidea (\d+[a-z]*)\b", re.I)
RUN_VERSION_RE = re.compile(r"\bv\d{1,3}\b")
# a version named as the baseline or the source of an idea ('carried from v112 or v114', 'against v7'), not as its own run
BASELINE_RE = re.compile(r"\b(?:against|over|vs|versus|from|minus|than|reuses?|uses?|like)\s+v\d{1,3}\b"
                         r"(?:\s*(?:,|or|and|to)\s*v?\d{1,3}\b)*", re.I)
QUOTED_RUN_RE = re.compile(r"`([^`]{6,80})`|\"([^\"]{6,80})\"")
TRAIN_NAME_RE = re.compile(r"\b(?:train|training|coarse|phase|teacher)\b", re.I)
JUDGE_NAME_RE = re.compile(r"\b(?:predict|predicted|eval|evaluate|grade|grader|score|scorecard|verdict|compare|judge|"
                           r"against|tta|check|read|reading)\b|\bvs\b", re.I)
BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
STAGE2_NOT_RUN_RE = re.compile(r"stage 2[^;]{0,30}?\b(?:not run|not started|did not run|never ran|not reached)")
STAGE1_RE = re.compile(r"\b(\d{2,3}[a-z]?)\b\s+(?:stage 1\s+)?(PASSED|KILLED)\b")
DATE_RE = re.compile(r"\d{4}-\d\d-\d\d(?: \d\d:\d\d)?")
SECRET_RE = re.compile(r"(key|token|secret|password|passwd|auth)\s*[=:]\s*\S+", re.I)
LONG_RE = re.compile(r"[A-Za-z0-9+/=]{32,}")

NOT_KEPT_WORDS = ("not kept", "dropped", "fail", "worse", "closed")
MEASURED_WORDS = ("measured", "reported", "scored", "behind", "stays", "test opened", "info")
# first match wins; the line is the work's own name for the modality, the same order as the README's headings
MODALITY_RULES = [
    (r"spine mri|foramen|disc grad|herniation|canal|lss", "spine_mri"),
    (r"spine x-ray|slip", "spine_xray"),
    (r"mammo|cmmd|cbis", "mammo"),
    (r"chest|taix|nih", "chest_xray"),
    (r"lung|nodule|cpm|fpr", "lung"),
    (r"\bct\b|segmenter|aort|splen|spleen", "ct"),
    (r"x-ray|fracture|kids", "xray"),
]


def redact(text):
    """Hide a secret-looking key=value pair and any long base64 or hex run; None stays None."""
    if text is None:
        return None
    text = SECRET_RE.sub(lambda m: m.group(1) + "=[redacted]", text)
    return LONG_RE.sub("[redacted]", text)


def number(text):
    """The number a cell starts with (+0.02, 0.40, 2.7 (text)), else None."""
    m = re.match(r"\s*(%s)" % NUM, text or "")
    return float(m.group(1)) if m else None


def interval(text):
    """(lo, hi) from the first 'a to b' in the text, else (None, None)."""
    m = RANGE_RE.search(text or "")
    return (float(m.group(1)), float(m.group(2))) if m else (None, None)


def id_key(n):
    """Sort key: 148 before 152 before 152b before 153, and 46a before 46b."""
    m = re.match(r"(\d+)([a-z]*)$", n)
    return (int(m.group(1)), m.group(2)) if m else (10 ** 9, n)


def first_bold(status):
    m = re.search(r"\*\*(.+?)\*\*", status or "")
    return m.group(1).strip().lower() if m else ""


# The words a status uses for a decision, upper case only (prose says "kept" too). A status grows as the idea moves
# ("bar written 22:14 (trial 10, v114); trial 10 NOT KEPT (2026-10-05 04:54 ...)"), so the last one is the verdict.
DECISION_RE = re.compile(r"\bNOT KEPT\b|\bKEPT\b|\bDROPPED\b|\bKILLED\b|\bBETTER\b|\bPASSED\b")
MEASURED_RE = re.compile(r"\bSTAYS ON (?:DEVELOPMENT|VAL)\b|\bBEHIND\b|\bLEVEL\b|\bREPORTED\b|\bMEASURED\b|\bSCORED\b")
DECISION_VERDICT = {"NOT KEPT": "not_kept", "DROPPED": "not_kept", "KEPT": "kept", "BETTER": "kept",
                    "KILLED": "killed_stage1"}
# The verdicts that settle an idea's keep-or-lose question, the one definition every reader imports (patterns.py,
# predictions.py): a stage-1 kill is "not kept, stage 1 KILLED", a loss like any other.
DECIDED = ("kept", "not_kept", "killed_stage1")


def bold_verdict(span):
    """The verdict a bold span names, as DECISION_VERDICT keys it: its last NOT KEPT, KEPT, DROPPED, KILLED or BETTER,
    any case ('KEPT, not passed' is KEPT; 'not better' is NOT KEPT). PASSED is a stage marker, not a verdict, so a
    span that names only PASSED gives None."""
    hits = re.findall(r"\b(?:not better|not kept|kept|dropped|killed|better)\b", span or "", re.I)
    if not hits:
        return None
    word = re.sub(r"\s+", " ", hits[-1]).upper()
    return "NOT KEPT" if word == "NOT BETTER" else word


def decision_hits(text):
    """The decision words in capitals (NOT KEPT, KEPT, DROPPED, KILLED, BETTER, PASSED) in a plain text, except a word
    that names the bar rather than a result: 'short of the BETTER pass', 'under BETTER'."""
    out = []
    for m in DECISION_RE.finditer(text):
        before, after = text[:m.start()].lower(), text[m.end():m.end() + 6].lower()
        if re.search(r"\b(?:the|short of|under|needs?)\s*$", before) or after.startswith(" pass"):
            continue
        out.append(m.group(0))
    return out


def verdict_of(status, stage1_kill, stage1_pass):
    """The verdict of the status cell. A stage-1 kill (the stage-1 README's mark, or KILLED in the cell) comes first.
    Then the last bold verdict: a status grows, and its newest verdict is in bold ('**stage 1 PASSED** ... **NOT
    KEPT**'), while a bar named in prose ('short of the BETTER pass') decides nothing. Then the last decision word in
    capitals; without one, the first bold words. Returns (verdict, named) where named is False when no rule named it,
    so --check can list it."""
    if stage1_kill or re.search(r"\bKILLED\b", plain(status or "")):
        return "killed_stage1", True
    bold = [v for v in (bold_verdict(span) for span in BOLD_RE.findall(status or "")) if v]
    if bold:
        return DECISION_VERDICT[bold[-1]], True
    words = decision_hits(plain(status or ""))
    text = plain(status or "").lower()
    if words:
        last = words[-1]
        if last in DECISION_VERDICT:
            return DECISION_VERDICT[last], True
        # a bench is stage 1's first half: 156's "the bench PASSED" (2026-10-13) left its run queued, not kept
        if "bench passed" in text:
            return "queued", True
        # PASSED: a stage-1 pass, unless a later stage is named as running or done
        return ("passed_stage1", True) if ("stage 1" in text or stage1_pass) else ("kept", True)
    # a measurement with no decision: STAYS ON DEVELOPMENT (a test look not earned), BEHIND, LEVEL, REPORTED
    if MEASURED_RE.search(plain(status or "")):
        return "measured", True
    word = first_bold(status)
    if word.startswith("kept") or word.startswith("better"):
        return "kept", True
    if word.startswith(NOT_KEPT_WORDS):
        return "not_kept", True
    if word.startswith("passed"):
        return ("passed_stage1", True) if "stage 1" in text else ("other", False)
    if word.startswith(MEASURED_WORDS) or re.match(r"[-+]?\d", word):
        return "measured", True
    if stage1_pass:
        return "passed_stage1", True
    # a bar waiting for its card ("bar written, not slotted ... queued for a card window") is queued, not unnamed
    if "queued" in text or "running" in text:
        return "queued", True
    if word:
        return "other", False
    return "untested", True


def stage_reached(status, verdict):
    """1 for a stage-1 kill or pass, or a stage 1 with stage 2 not run ('stage 2 not run' is not a stage 2). 2 when the
    status names stage 2 as run, or a kept or not-kept verdict follows a stage-1 pass (the README records that run as
    the verdict, '**stage 1 PASSED** ... **NOT KEPT**'). Else null."""
    text = plain(status or "").lower()
    if verdict in ("killed_stage1", "passed_stage1"):
        return 1
    stage2_not_run = STAGE2_NOT_RUN_RE.search(text) is not None
    if "stage 2" in text and not stage2_not_run:
        return 2
    if "stage 1" in text:
        if verdict in ("kept", "not_kept") and "stage 1 passed" in text and not stage2_not_run:
            return 2
        return 1
    return None


def modality_of(text):
    low = text.lower()
    for pattern, name in MODALITY_RULES:
        if re.search(pattern, low):
            return name
    return None


def rows_by_id(path, first_table_only=False):
    """{idea id: (line number, cells)} for each table row that starts with an id (first row wins). first_table_only
    keeps the first table's rows alone: the README's idea table comes first, and its later tables (sizes, budgets)
    also start rows with numbers."""
    out = {}
    started = False
    for no, line in enumerate(io.open(path, encoding="utf-8").read().splitlines(), 1):
        m = ID_ROW_RE.match(line)
        if first_table_only and started and not line.startswith("|"):
            break
        if m and m.group(1) not in out:
            out[m.group(1)] = (no, cells(line))
            started = True
    return out


def heading_index(path):
    """{idea id: (line prefix or None, section text lowercased)} from each '### ' heading that names an idea. The line is
    the heading's text before its first colon ('### Spine MRI: ...' gives 'Spine MRI')."""
    lines = io.open(path, encoding="utf-8").read().splitlines()
    out = {}
    for i, line in enumerate(lines):
        if not line.startswith("### "):
            continue
        head = line[4:]
        end = next((j for j in range(i + 1, len(lines)) if lines[j].startswith(("## ", "### "))), len(lines))
        body = "\n".join(lines[i:end]).lower()
        prefix = head.split(":", 1)[0].strip() if ":" in head else None
        for n in set(HEAD_IDEA_RE.findall(head)):
            out.setdefault(n, (prefix, body))
    return out


def stage1_marks(paths):
    """{idea id: set of 'PASSED' and/or 'KILLED'} from the stage-1 READMEs' lines."""
    marks = {}
    for path in paths:
        for line in io.open(path, encoding="utf-8").read().splitlines():
            for n, word in STAGE1_RE.findall(line):
                marks.setdefault(n, set()).add(word)
    return marks


RANK = {"train": 0, "other": 1, "judge": 2}


def run_class(name):
    """'judge' for a judging, grading or compare row, 'train' for a training row, else 'other'. A judge word wins, so
    'train v7 vs v6' is a comparison and not a training run."""
    if JUDGE_NAME_RE.search(name):
        return "judge"
    return "train" if TRAIN_NAME_RE.search(name) else "other"


def ledger_rows(paths):
    """One dict per ledger row with a numeric seconds: its net seconds (seconds minus numbers.card_wait_s, 0 when that is
    not a number), its class, the first 'idea <id>' it names (or None), and the versions in its name. A bad line is
    skipped, never fatal."""
    out = []
    for path in paths:
        for line in io.open(path, encoding="utf-8").read().splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if not isinstance(row, dict):
                continue
            secs = row.get("seconds")
            if not isinstance(secs, (int, float)) or isinstance(secs, bool):
                continue
            numbers = row.get("numbers")
            wait = numbers.get("card_wait_s") if isinstance(numbers, dict) else None
            if isinstance(wait, dict):
                wait = wait.get("value")
            if not isinstance(wait, (int, float)) or isinstance(wait, bool):
                wait = 0.0
            name = str(row.get("name") or "")
            note = str(row.get("note") or "")
            mention = MENTION_RE.search(name) or MENTION_RE.search(note)
            out.append({"name": name.lower(), "class": run_class(name), "net": secs - wait,
                        "mention": mention.group(1) if mention else None,
                        "versions": set(RUN_VERSION_RE.findall(name.lower()))})
    return out


def run_tokens(text):
    """The run names a README text quotes: its versions (v116) and its quoted run names (`train fold 0 v9`), but not the
    versions it names as a baseline or source (BASELINE_RE). A quoted phrase counts only with a number in it, so prose
    in quotation marks is not a run name. Quotes are read before plain() strips the backticks."""
    own = BASELINE_RE.sub(" ", text or "")
    quoted = [a or b for a, b in QUOTED_RUN_RE.findall(own)]
    return {"versions": set(RUN_VERSION_RE.findall(plain(own).lower())),
            "quoted": {q.strip().lower() for q in quoted if re.search(r"\d", q)}}


def find_owner(row, source, row_tokens, body_tokens):
    """The idea one row goes to from one source: the 'idea <id>' it names, or the lowest id whose README table row
    (source 'row') or section body ('body') quotes the row's version or a quoted run name. None when none does."""
    if source == "explicit":
        return row["mention"]
    tokens = row_tokens if source == "row" else body_tokens
    hits = [n for n, t in tokens.items()
            if row["versions"] & t["versions"] or any(q in row["name"] for q in t["quoted"])]
    return min(hits, key=id_key) if hits else None


def assign_card(rows, row_tokens, body_tokens):
    """{row index: idea id}: each ledger row goes to at most one idea. Training rows are placed first, then other rows,
    then judging, grading and compare rows, and an idea keeps the best class it reached: a judging row never goes to an
    idea that owns a training row. Within a class: the explicit 'idea <id>', then the README table row's run names,
    then the section body's."""
    owner, best = {}, {}
    for rank in (0, 1, 2):
        for source in ("explicit", "row", "body"):
            for i, row in enumerate(rows):
                if i in owner or RANK[row["class"]] != rank:
                    continue
                idea = find_owner(row, source, row_tokens, body_tokens)
                if idea is None or best.get(idea, rank) < rank:
                    continue
                owner[i] = idea
                best[idea] = rank
    return owner


def card_by_idea(rows, owner):
    """{idea id: (card seconds, rows)} summed over the rows assigned to each idea."""
    totals = {}
    for i, idea in owner.items():
        total, hits = totals.get(idea, (0.0, 0))
        totals[idea] = (total + rows[i]["net"], hits + 1)
    return totals


def card_count(path):
    """(ideas with card_s set, ideas) in the ideas file already on disk; (None, None) when there is no file yet."""
    if not os.path.exists(path):
        return None, None
    total = with_card = 0
    for line in io.open(path, encoding="utf-8").read().splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict):
            total += 1
            with_card += row.get("card_s") is not None
    return with_card, total


def load_categories(path):
    if not os.path.exists(path):
        return {}
    try:
        with io.open(path, encoding="utf-8") as f:
            data = json.load(f)
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def predicted_metric(measure):
    """The measure up to its first comma, colon or bracket: 'CPM gain, fpr-v9 minus ...' gives 'CPM gain'."""
    return re.split(r",|:| \(", measure)[0].strip()[:80] or None


def build(readme_path, pred_path, stage1_paths, ledger_paths, categories_path, screens=None):
    """All format-3 rows, sorted by id, and the list of problems found while parsing them. screens is
    screen_record.newest_screens(): an idea with a screen row and no full-run verdict is at stage "screen", verdict
    "passed_screen" or "killed_screen" (a full-run verdict always wins)."""
    readme, pred = rows_by_id(readme_path, first_table_only=True), rows_by_id(pred_path)
    sections = heading_index(readme_path)
    marks = stage1_marks(stage1_paths)
    ledger = ledger_rows(ledger_paths)
    row_tokens = {n: run_tokens("%s %s" % (r[1], r[-1])) for n, (_, r) in readme.items() if len(r) >= 5}
    body_tokens = {n: run_tokens(body) for n, (_, body) in sections.items()}
    card = card_by_idea(ledger, assign_card(ledger, row_tokens, body_tokens))
    cats = load_categories(categories_path)
    problems = []
    rows = []
    for n in sorted(set(readme) | set(pred), key=id_key):
        rl, r = readme.get(n, (None, None))
        pl, p = pred.get(n, (None, None))
        if r is None:
            problems.append("%s: in PREDICTIONS (line %d) but not in the README table" % (n, pl))
        if p is None:
            problems.append("%s: in the README table (line %d) but not in PREDICTIONS" % (n, rl))
        if r is not None and len(r) < 5:
            problems.append("%s: README row has %d cells, need 5" % (n, len(r)))
        if p is not None and len(p) < 9:
            problems.append("%s: PREDICTIONS row has %d cells, need 9" % (n, len(p)))
        status = r[-1] if r and len(r) >= 5 else ""
        name = r[1] if r and len(r) >= 5 else ""
        line, body = sections.get(n, (None, ""))
        stage = marks.get(n, set())
        if r is not None:
            verdict, named = verdict_of(status, "KILLED" in stage, "PASSED" in stage)
        else:
            verdict, named = None, True
            if "PASSED" in stage or "KILLED" in stage:
                verdict, named = ("killed_stage1" if "KILLED" in stage else "passed_stage1"), True
        if r is not None and not named:
            problems.append("%s: verdict not named, status starts %r" % (n, plain(status)[:80]))
        plain_name = plain(name) if name else None
        measure = plain(p[2]) if p and len(p) >= 9 else None
        point, chance = (number(p[3]), number(p[5])) if p and len(p) >= 9 else (None, None)
        lo, hi = interval(p[4]) if p and len(p) >= 9 else (None, None)
        for label, raw in (("point", p[3] if p and len(p) >= 9 else ""), ("chance", p[5] if p and len(p) >= 9 else "")):
            if raw.strip() and number(raw) is None:
                problems.append("%s: PREDICTIONS %s %r is not a number" % (n, label, raw))
        if p and len(p) >= 9 and p[4].strip() and lo is None:
            problems.append("%s: PREDICTIONS 80%% range %r has no 'a to b'" % (n, p[4]))
        res_raw = p[6] if p and len(p) >= 9 else ""
        res_value = number(res_raw) if res_raw.strip() else None
        rlo, rhi = interval(res_raw)
        if rlo is None:
            rlo, rhi = interval(plain(status))
        card_total, card_hits = card.get(n, (None, 0))
        judged = p[7].strip() if p and len(p) >= 9 else ""
        bar = p[1].strip() if p and len(p) >= 9 else ""
        moonshot = bool(measure and "moonshot" in measure.lower()) or bool(plain_name and "moonshot" in plain_name.lower()) \
            or "moonshot" in body
        rows.append({
            "id": n,
            "title": redact(plain_name[:200]) if plain_name else None,
            "modality": modality_of("%s %s" % (line or "", plain_name or "")),
            "line": line,
            "categories": cats.get(n, []),
            "moonshot": moonshot,
            "predicted": {
                "point": point, "lo": lo, "hi": hi, "chance": chance,
                "metric": redact(predicted_metric(measure)) if measure else None,
                "unit": None,
                "text": redact(measure[:400]) if measure else None,
            },
            "verdict": verdict,
            "result": {
                "value": res_value, "lo": rlo, "hi": rhi,
                "text": redact(plain(status)[:400]) if status else None,
            },
            "stage_reached": stage_reached(status, verdict),
            "card_s": round(card_total, 1) if card_hits else None,
            "card_s_method": "sum of ledger seconds minus numbers.card_wait_s over the rows assigned to this idea, "
                             "training rows first (assign_card); null when no row is assigned",
            "dates": {
                "bar": DATE_RE.search(bar).group(0) if DATE_RE.search(bar) else None,
                "verdict": DATE_RE.search(judged).group(0) if DATE_RE.search(judged) else None,
            },
            "source": {"readme_line": rl, "predictions_line": pl},
        })
    for row in rows:
        s = (screens or {}).get(row["id"])
        if s and row["verdict"] in (None, "untested"):
            row["verdict"] = "passed_screen" if s["verdict"] == "pass" else "killed_screen"
            row["stage_reached"] = "screen"
    return rows, problems


def write(rows, out):
    if os.path.dirname(out):
        os.makedirs(os.path.dirname(out), exist_ok=True)
    with io.open(out, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def selftest():
    """Made-up README, PREDICTIONS, stage-1 README and ledger in a temp folder; checks the fields the tool fills."""
    tmp = tempfile.mkdtemp(prefix="ideas_register_")
    try:
        def put(name, text):
            path = os.path.join(tmp, name)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with io.open(path, "w", encoding="utf-8", newline="\n") as f:
                f.write(text)
            return path

        readme = put("README.md", "\n".join([
            "# Efficiency",
            "### CT: spleen read (idea 150, written 2026-10-05)",
            "| 150 | **Spleen read** | why | cost | **KEPT** (2026-10-06): +0.010 (+0.002 to +0.020) |",
            "| 153 | **CT finest token=abc123** | why | cost | **not kept** (2026-10-13 08:03): below the bar |",
            "| 154 | **Made pass then not kept** | why | cost | **stage 1 PASSED** (2026-10-13 05:22): early-stop 0.84. "
            "**NOT KEPT** (2026-10-13 11:40): v15 against v7 on validation -0.001, NOT WORSE, short of the BETTER pass |",
            "| 155 | **Made stage 2 not run** | why | cost | **not kept** (2026-10-13 11:07): stage 1 PASSED 10:36 "
            "(3 of 3 pairs); stage 2 not run: a ceiling of 1.001x |",
            "| 156 | **Made training idea** | why | cost | **KEPT** (2026-10-13): +0.01 on fold 0 |",
            "| 157 | **Made bench pass** | why | cost | **the bench PASSED** (2026-10-13 12:06): fits at batch 64. "
            "**The owner's word** (11:12): the rest waits for card windows (`next.queue`) |",
            "| 158 | **Made second idea** | why | cost | **KEPT** (2026-10-13): +0.00 |",
            "",
            "### CT: made training run (idea 156, written 2026-10-13)",
            "The run `train fold 0 v9` gained +0.01 on fold 0.",
            "",
            "### CT: made second run (idea 158, written 2026-10-13)",
            "It reuses `train fold 0 v9`, so that run must not count twice.",
            "",
        ]))
        pred = put("PREDICTIONS.md", "\n".join([
            "| idea | written | measure | point | 80% range | chance kept | result | judged | kept |",
            "| 150 | 2026-10-05 10:00 | CPM gain, the spleen minus the old | +0.005 | 0 to +0.010 | 0.40 | +0.0100 "
            "| 2026-10-06 12:00 | yes |",
            "| 152b | 2026-10-13 09:10 | CT splenomegaly | 0.96 | 0.91 to 0.985 | 0.80 | | | |",
            "| 153 | 2026-10-13 02:00 | CT finest, 1.5 mm | 0.90 | 0.85 to 0.95 | 0.30 | 0.8897 | 2026-10-13 08:03 | no |",
            "",
        ]))
        stage1 = put(os.path.join("work", "round-x", "stage1", "README.md"),
                     "- 08:03, 153 KILLED (0.8897 against 0.8909)\n")
        ledger = put(os.path.join("ledger", "experiment.jsonl"), "\n".join([
            json.dumps({"name": "idea 150: run", "note": "", "seconds": 100.0,
                        "numbers": {"card_wait_s": {"unit": "s", "value": 40.0}}}),
            json.dumps({"name": "x", "note": "for idea 150", "seconds": 5.0}),
            json.dumps({"name": "train fold 0 v9", "note": "", "seconds": 100.0,
                        "numbers": {"card_wait_s": {"unit": "s", "value": 10.0}}}),
            json.dumps({"name": "predict dev v9", "note": "", "seconds": 2.0}),
            "not json",
            "",
        ]))
        rows, problems = build(readme, pred, [stage1], [ledger], os.path.join(tmp, "none.json"))
        by = {r["id"]: r for r in rows}
        # a screen row (read through screen_record) moves an idea with no full-run verdict to stage "screen"
        screen_file = put(os.path.join("records", "ideas", "screens.jsonl"), "\n".join([
            json.dumps({"idea": "152b", "model": "ct", "verdict": "pass", "at": "2026-11-08T09:00:00Z"}),
            json.dumps({"idea": "153", "model": "ct", "verdict": "pass", "at": "2026-11-08T09:00:00Z"}),
            "",
        ]))
        screens = screen_record.newest_screens(tmp)
        rows_s, _ = build(readme, pred, [stage1], [ledger], os.path.join(tmp, "none.json"), screens)
        by_s = {r["id"]: r for r in rows_s}
        assert os.path.exists(screen_file) and by_s["152b"]["verdict"] == "passed_screen", by_s["152b"]
        assert by_s["152b"]["stage_reached"] == "screen", by_s["152b"]
        assert by_s["153"]["verdict"] == "killed_stage1" and by_s["153"]["stage_reached"] == 1, by_s["153"]
        killed = {"152b": {"verdict": "fail"}}
        by_k = {r["id"]: r for r in build(readme, pred, [stage1], [ledger], os.path.join(tmp, "none.json"), killed)[0]}
        assert by_k["152b"]["verdict"] == "killed_screen" and by_k["152b"]["stage_reached"] == "screen", by_k["152b"]
        assert by["152b"]["verdict"] is None and by["152b"]["stage_reached"] is None, "no screen, no change"
        assert by["150"]["verdict"] == "kept", by["150"]["verdict"]
        assert by["150"]["card_s"] == 65.0, by["150"]["card_s"]
        assert by["150"]["predicted"]["lo"] == 0.0 and by["150"]["predicted"]["hi"] == 0.01
        assert by["150"]["result"]["value"] == 0.01 and by["150"]["line"] == "CT"
        assert by["153"]["verdict"] == "killed_stage1" and by["153"]["stage_reached"] == 1
        # a stage-1 pass, then NOT KEPT: the NOT KEPT is the stage-2 run, and 'BETTER' in prose decides nothing
        assert by["154"]["verdict"] == "not_kept" and by["154"]["stage_reached"] == 2, by["154"]
        # 'stage 2 not run' is not a stage-2 run
        assert by["155"]["verdict"] == "not_kept" and by["155"]["stage_reached"] == 1, by["155"]
        # a bench pass with the run still to come is queued, while a bare **PASSED** stays a kept verdict
        assert by["157"]["verdict"] == "queued", by["157"]
        assert not stage_conflict("not_kept", 2) and stage_conflict("kept", 1) and stage_conflict("passed_stage1", 2)
        # the training run's seconds, net of the wait; the judging row is not added, and the run goes to one idea only
        assert by["156"]["card_s"] == 90.0, by["156"]["card_s"]
        assert by["158"]["card_s"] is None, by["158"]["card_s"]
        assert by["152b"]["title"] is None and by["152b"]["verdict"] is None and by["152b"]["card_s"] is None
        assert any("152b" in p for p in problems), problems
        assert "abc123" not in json.dumps(rows), "a token value reached the output"
        assert by["150"]["categories"] == []
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("selftest ok")


def stage_conflict(verdict, stage):
    """True when a verdict and its stage cannot both be right: a stage-1 verdict (killed or passed) that is not stage 1,
    or a kept verdict that stopped at stage 1."""
    if verdict in ("killed_stage1", "passed_stage1"):
        return stage != 1
    return verdict == "kept" and stage == 1


def print_mismatches(rows, readme_path):
    """Every idea whose stage_reached and verdict disagree, with the README line that says it. Writes nothing."""
    lines = io.open(readme_path, encoding="utf-8").read().splitlines()
    bad = [r for r in rows if stage_conflict(r["verdict"], r["stage_reached"])]
    for r in bad:
        no = r["source"]["readme_line"]
        print("%s: verdict %s, stage_reached %s, README line %s: %s"
              % (r["id"], r["verdict"], r["stage_reached"], no, redact(lines[no - 1])[:300] if no else "(none)"))
    print("%d mismatches of %d ideas" % (len(bad), len(rows)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--check", action="store_true", help="print every id, row and status that could not be parsed")
    ap.add_argument("--mismatches", action="store_true",
                    help="print every idea whose stage_reached and verdict disagree, with its README line; writes nothing")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    ledger = [p for p in sorted(glob.glob(LEDGER)) if not TEST_WORDS_RE.search(os.path.basename(p))]
    readme = doc_path("docs/efficiency/README.md")
    pred = doc_path("docs/efficiency/PREDICTIONS.md")
    if a.mismatches:
        rows, _ = build(readme, pred, sorted(glob.glob(STAGE1)), ledger, CATEGORIES, screen_record.newest_screens())
        return print_mismatches(rows, readme)
    before = card_count(a.out)
    # a screen's result reaches the row through screen_record, the one record the GPU runner reads (no 'screen' field
    # is carried in this file: tools/screen_ideas.py writes its marks through screen_record since e5d62b0)
    rows, problems = build(readme, pred, sorted(glob.glob(STAGE1)), ledger, CATEGORIES, screen_record.newest_screens())
    if a.check:   # a check writes nothing: the rebuild from the docs drops every row registered only here (2026-11-09:
        # a --check run cut ideas.jsonl from 204 rows to 169, ideas 170 to 203 being in this file alone)
        print("%d ideas built from the docs, %d in %s (nothing written)" % (len(rows), before[1] or 0, a.out))
        for p in problems:
            print("  " + p)
        return
    write(rows, a.out)
    after = sum(1 for r in rows if r["card_s"] is not None)
    if before[0] is None:
        print("card_s set: no file before, %d of %d after" % (after, len(rows)))
    else:
        print("card_s set: before %d of %d, after %d of %d" % (before[0], before[1], after, len(rows)))
    print("%d ideas -> %s (%d parse notes)" % (len(rows), a.out, len(problems)))
    if a.check:
        for p in problems:
            print("  " + p)


if __name__ == "__main__":
    main()

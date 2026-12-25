"""The repo's docs live in the CrAInium (docs home `cloud`), not on disk.

doc_path(rel) gives the local folder copy the CrAInium docs tool reads from, joined with the doc's
path (for example "docs/DISTRUST.md"). write_doc(rel, text) puts the text back through the same
tool, so the CrAInium holds it and the manifest's sha256 is the sha of the LF text.

The CrAInium refuses a doc of about 1 MB, so a longer one is held in parts (<doc>.part-01.md, ...) and the doc itself
is a short page naming how many there are and the sha256 of the whole. doc_path joins them again under work/ and
refuses a joined text whose sha256 is not that one.

No disk copy is kept here: a doc that is not in the CrAInium is an error, not a fallback.
"""
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
_SCRATCH = REPO / "work" / "crainium-write"
_JOINED = REPO / "work" / "crainium-read"
PART_BYTES = 400_000
_PARTS = re.compile(r"^<!-- held in (\d+) parts, sha256 ([0-9a-f]{64}) -->$", re.M)


def _cli():
    """Connections' docs tool. Connections is the folder RAIDIOLOGY_CONNECTIONS names, else the one found as
    connections/Connections beside a folder above this checkout (a linked worktree sits deeper than the main one)."""
    named = os.environ.get("RAIDIOLOGY_CONNECTIONS")
    roots = [Path(named)] if named else [up / "connections" / "Connections" for up in REPO.parents]
    for root in roots:
        for name in ("crainium-docs-cli.ts", "crainium-docs-cli.mjs"):
            if (root / "scripts" / name).is_file():
                return root / "scripts" / name
    raise RuntimeError("Connections' docs tool was not found: set RAIDIOLOGY_CONNECTIONS to the Connections folder")


def _run_cli(*args):
    cmd = ["node", str(_cli()), *args[:1], "--checkout", str(REPO), *args[1:]]
    done = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if done.returncode != 0:
        raise RuntimeError("crainium-docs-cli %s failed (exit %d): %s" % (args[0], done.returncode, done.stdout + done.stderr))
    return done.stdout


_base_cache = []


def base_dir(refresh=False):
    """The local folder holding the repo's docs. Fresh on the first call of a process and whenever refresh=True
    (a stale snapshot misses new docs); later calls reuse that first answer."""
    if refresh or not _base_cache:
        answer = json.loads(_run_cli("base", "--max-age-ms", "0"))
        if answer.get("home") != "cloud" or not answer.get("base"):
            raise RuntimeError("the repo's docs are not in the CrAInium (home %r)" % answer.get("home"))
        _base_cache[:] = [answer["base"]]
    return _base_cache[0]


def doc_path(rel):
    """Local path of a doc held in the CrAInium, e.g. doc_path("docs/DISTRUST.md")."""
    rel = rel.replace("\\", "/")
    if not rel.startswith("docs/") or not rel.endswith(".md"):
        raise ValueError("a CrAInium doc is docs/...md, not %r" % rel)
    path = os.path.join(base_dir(), *rel.split("/"))
    if not os.path.isfile(path):
        raise FileNotFoundError("%s is not in the CrAInium docs (looked at %s)" % (rel, path))
    with open(path, encoding="utf-8") as f:
        held = _PARTS.search(f.read(2000))
    return _joined(rel, path, int(held[1]), held[2]) if held else path


def _part(rel, n):
    return "%s.part-%02d.md" % (rel[:-3], n)


def _joined(rel, path, count, sha):
    text = ""
    for n in range(1, count + 1):
        part = os.path.join(os.path.dirname(path), os.path.basename(_part(rel, n)))
        if not os.path.isfile(part):
            raise FileNotFoundError("part %d of %d of %s is not in the CrAInium docs" % (n, count, rel))
        with open(part, encoding="utf-8") as f:
            text += f.read()
    if hashlib.sha256(text.encode("utf-8")).hexdigest() != sha:
        raise RuntimeError("the %d parts of %s do not add up to the doc that was written" % (count, rel))
    out = _JOINED / sha / rel.replace("/", "__")
    if not out.is_file():
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name("%s.%d" % (out.name, os.getpid()))
        tmp.write_text(text, encoding="utf-8", newline="\n")
        os.replace(tmp, out)
    return str(out)


def split(text, size=None):
    """The text cut between lines into pieces of at most `size` bytes (a single longer line stays whole)."""
    size = size or PART_BYTES
    parts, piece, used = [], [], 0
    for line in text.splitlines(keepends=True):
        n = len(line.encode("utf-8"))
        if piece and used + n > size:
            parts.append("".join(piece))
            piece, used = [], 0
        piece.append(line)
        used += n
    return parts + ["".join(piece)] if piece else parts


def read_doc(rel):
    with open(doc_path(rel), encoding="utf-8") as f:
        return f.read()


def write_doc(rel, text):
    """Put text at a CrAInium doc path (replaces a held doc)."""
    rel = rel.replace("\\", "/")
    if not rel.startswith("docs/") or not rel.endswith(".md"):
        raise ValueError("a CrAInium doc is docs/...md, not %r" % rel)
    text = text.replace("\r\n", "\n")
    if len(text.encode("utf-8")) > PART_BYTES:
        parts = split(text)
        for n, piece in enumerate(parts, 1):
            _put(_part(rel, n), piece)
        text = "# %s\n\n<!-- held in %d parts, sha256 %s -->\n\nToo long for one page. Read in order:\n\n%s" % (
            rel, len(parts), hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "".join("- [part %d](%s)\n" % (n, _part(rel, n).rsplit("/", 1)[-1]) for n in range(1, len(parts) + 1)))
    _put(rel, text)    # the page that names the parts goes last: until then the earlier doc stands
    _base_cache.clear()


def _put(rel, text):
    _SCRATCH.mkdir(parents=True, exist_ok=True)
    staged = _SCRATCH / rel.replace("/", "__")
    with open(staged, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    _run_cli("write", "--path", rel, "--file", str(staged))


if __name__ == "__main__":
    sys.stdout.write(doc_path(sys.argv[1]) + "\n")

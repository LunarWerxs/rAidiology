"""The repo's docs live in the CrAInium (docs home `cloud`), not on disk.

doc_path(rel) gives the local folder copy the CrAInium docs tool reads from, joined with the doc's
path (for example "docs/DISTRUST.md"). write_doc(rel, text) puts the text back through the same
tool, so the CrAInium holds it and the manifest's sha256 is the sha of the LF text.

No disk copy is kept here: a doc that is not in the CrAInium is an error, not a fallback.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
_SCRATCH = REPO / "work" / "crainium-write"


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
    return path


def read_doc(rel):
    with open(doc_path(rel), encoding="utf-8") as f:
        return f.read()


def write_doc(rel, text):
    """Put text at a CrAInium doc path (replaces a held doc)."""
    rel = rel.replace("\\", "/")
    if not rel.startswith("docs/") or not rel.endswith(".md"):
        raise ValueError("a CrAInium doc is docs/...md, not %r" % rel)
    _SCRATCH.mkdir(parents=True, exist_ok=True)
    staged = _SCRATCH / rel.replace("/", "__")
    with open(staged, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    _run_cli("write", "--path", rel, "--file", str(staged))
    _base_cache.clear()


if __name__ == "__main__":
    sys.stdout.write(doc_path(sys.argv[1]) + "\n")

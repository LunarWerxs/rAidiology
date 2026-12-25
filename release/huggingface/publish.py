"""Build one model's folder (card, licence, weights) on this computer. It never uploads: see NEVER UPLOADED below.

A card is a file in release/cards/ (for example release/cards/disc-grader.md). This script puts together a
folder with three kinds of file:

  README.md   release/huggingface/README.template.md with {{CARD}} replaced by the card text
  LICENSE     the proprietary rAidiology Software License text at the root of this repository
  weights     the version folders you list after --weights-dir. Each folder keeps its name, so
              ../Models/disc-grader-v133/fold0.pt goes in as disc-grader-v133/fold0.pt, the path the card's table uses

From a folder it takes only the fold networks (fold0.pt to fold9.pt, with an optional prefix such as LA-), .onnx and
.safetensors files, and a config file by its known name (meta.json, grader.json, config.json) that sits beside a weight
file. Training logs, scores, fingerprints and scratch networks stay behind, and the count is printed. A model with
other file names needs --include PATTERN. A name like segmenter-v121=PATH gives a folder another name in the
repository, for when two folders have the same name (for example two folders called model).

It prints every file with its size and sha256. Give --out FOLDER to keep the folder.

  python release/huggingface/publish.py disc-grader --weights-dir ../Models/disc-grader-v133 --out FOLDER

Links in a card must be full web addresses (http:// or https://) or a #anchor in the same card, because the card is
also read outside this repository. A card with any other link is refused, and the line is named.

The paid models are the cards Schedule A of COMMERCIAL-LICENSE.md lists as covered. If the licence is missing or its
Schedule A cannot be read, nothing is built.

NEVER UPLOADED (owner, 2026-12-25): the models are not put anywhere public, Hugging Face included, private or gated
pages too, and the pages that were there have been removed. --push is refused and there is no upload code here. What is
left builds a card, its licence and its weights into a folder on this computer. Standard library only."""
import argparse
import fnmatch
import hashlib
import os
import re
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
RELEASE = os.path.dirname(HERE)
ROOT = os.path.dirname(RELEASE)
CARDS = os.path.join(RELEASE, "cards")
TEMPLATE = os.path.join(HERE, "README.template.md")
LICENSE = os.path.join(ROOT, "LICENSE")
COMMERCIAL = os.path.join(ROOT, "COMMERCIAL-LICENSE.md")

PLACEHOLDER = "{{CARD}}"
GATE_PLACEHOLDER = "{{GATE_NOTE}}"
# A covered model's row in Schedule A names its card as `release/cards/<name>.md`.
PAID_ROW = re.compile(r"`release/cards/([A-Za-z0-9._-]+)\.md`")
# What the gate form says above its fields, by gate. No double quote: it sits inside a quoted YAML string.
GATE_NOTES = {
    "auto": "Private internal repository. Public downloads are disabled; commercial subscription required.",
    "manual": ("Private repository. These models are proprietary and licensed only by paid commercial subscription at "
               "https://github.com/LunarWerxs/rAidiology/blob/main/COMMERCIAL-LICENSE.md. No free downloads are granted."),
}
# The file kinds models are saved as here (records/provenance/manifest.py lists the same).
WEIGHT_SUFFIXES = (".pt", ".pth", ".onnx", ".safetensors", ".bin", ".xml")
# What a weights folder gives up by default. Everything else in it (training logs, scores, fingerprints, scratch
# networks) stays behind, so a scan, an image, an archive or a person's data can never be picked up by accident.
FOLDER_PATTERNS = ("*fold[0-9].pt", "*.onnx", "*.safetensors")
# A JSON file goes out only under one of these names, and only beside a weight file in the same folder.
CONFIG_NAMES = ("meta.json", "grader.json", "config.json", "finder.json")
RESERVED = ("readme.md", "license")  # names the script writes itself; a weights folder cannot take them
# Markdown link targets that are not a full web address or an anchor in the same card are refused (see read_card).
LINK = re.compile(r"!?\[[^\]\n]*\]\(\s*<?([^)\s>]*)")        # [text](target) and ![alt](target)
LINK_DEF = re.compile(r"^ {0,3}\[[^\]\n]+\]:[ \t]*<?(\S*)", re.M)  # [label]: target
FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,}).*?^ {0,3}\1[`~]*[ \t]*$", re.M | re.S)
CODE_SPAN = re.compile(r"(`+)(?:(?!\1).)+?\1")                    # one line only: an odd backtick must not hide later links
HTML_LINK = re.compile(r"""(?:href|src)\s*=\s*["']([^"']*)""", re.I)  # <a href="..."> and <img src="...">
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
REPO_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*")
MACHINE_PATH = re.compile(r"[A-Za-z]:[\\/]|/Users/|/home/")


def die(message, code=2):
    print(f"error: {message}", file=sys.stderr)
    sys.exit(code)


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def human(size):
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size} B" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024


def split_front_matter(text):
    """Return (front matter block including both --- lines, the rest), or (None, text) if there is none."""
    lines = text.lstrip("\ufeff").splitlines(keepends=True)
    if lines and lines[0].strip() == "---":
        for i in range(1, len(lines)):
            if lines[i].strip() == "---":
                return "".join(lines[: i + 1]), "".join(lines[i + 1:])
    return None, text


def blank_code(text):
    """The text with fenced code and inline code replaced by spaces, newlines kept: a link-shaped bit of code is not
    a link, and line numbers still match the card."""
    def blank(m):
        return re.sub(r"[^\n]", " ", m.group(0))
    return CODE_SPAN.sub(blank, FENCE.sub(blank, text))


def check_links(name, text):
    """A card is also read outside this repository, where a link into it (../../LICENSE) leads nowhere. Refuse every
    link target that is not a full web address or an anchor in the same card, and name each line."""
    clean = blank_code(text)
    bad = []
    for pattern in (LINK, LINK_DEF, HTML_LINK):
        for m in pattern.finditer(clean):
            target = m.group(1)
            if not target.lower().startswith(("http://", "https://", "#")):
                bad.append((clean.count("\n", 0, m.start(1)) + 1, target))
    if bad:
        shown = "; ".join(f"line {n}: '{t}'" for n, t in sorted(bad)[:12])
        more = f" (and {len(bad) - 12} more)" if len(bad) > 12 else ""
        die(f"release/cards/{name}.md has {len(bad)} link(s) that are not a full web address (http:// or https://) "
            f"or a #anchor: {shown}{more}. A card is also read outside this repository, where such a path leads nowhere")


def paid_cards():
    """The cards of the paid models: Schedule A's covered table in COMMERCIAL-LICENSE.md, lower-cased (Windows finds
    release/cards/Chest-Xray.md as chest-xray.md, so the name is compared without case). Fails closed: a licence that
    is missing, or whose Schedule A cannot be read or lists nothing, stops the build."""
    if not os.path.isfile(COMMERCIAL):
        die("no COMMERCIAL-LICENSE.md at the root of the repository; without it a paid model cannot be told from a "
            "free one, so nothing is built")
    with open(COMMERCIAL, encoding="utf-8") as f:
        text = f.read()
    start = text.find("## Schedule A")
    covered = text.find("Covered (code and weights):", start) if start >= 0 else -1
    end = text.find("Not covered:", covered) if covered >= 0 else -1
    if end < 0:
        die("COMMERCIAL-LICENSE.md has no Schedule A with a 'Covered (code and weights):' list followed by 'Not "
            "covered:'; without it a paid model cannot be told from a free one, so nothing is built")
    cards = {c.lower() for c in PAID_ROW.findall(text[covered:end])}
    if not cards:
        die("Schedule A of COMMERCIAL-LICENSE.md lists no covered card (rows naming `release/cards/<name>.md`); "
            "nothing is built")
    return cards


def gate_for(card):
    """'manual' (on request) for a paid model, 'auto' for a free one. Decided by Schedule A alone."""
    return "manual" if card.lower() in paid_cards() else "auto"


def check_repo_name(card, gate, repo_id):
    """A paid model's repository is named rAidiology-<card>, so review_requests.py finds it and answers its requests."""
    if gate == "manual" and repo_id and repo_id.split("/", 1)[1].lower() != f"raidiology-{card.lower()}":
        die(f"{card} is a paid model (Schedule A of COMMERCIAL-LICENSE.md), so its repository must be named "
            f"rAidiology-{card}; review_requests.py answers requests only there, and anywhere else they would wait")


def read_card(name):
    name = name[:-3] if name.endswith(".md") else name
    if not NAME.fullmatch(name):
        die(f"'{name}' is not a card name; give a file name from release/cards/ without a folder")
    path = os.path.join(CARDS, name + ".md")
    if not os.path.isfile(path):
        have = sorted(f[:-3] for f in os.listdir(CARDS) if f.endswith(".md")) if os.path.isdir(CARDS) else []
        die(f"no card release/cards/{name}.md; cards found: {', '.join(have) if have else 'none (the folder is empty or missing)'}")
    with open(path, encoding="utf-8") as f:
        text = f.read()
    front, _ = split_front_matter(text)
    if front is not None:
        die(f"release/cards/{name}.md starts with its own front matter; remove it, the template supplies it")
    if "{{" in text:
        die(f"release/cards/{name}.md still holds a {{{{ placeholder")
    if "not a medical device" not in text.lower():
        die(f"release/cards/{name}.md does not say 'not a medical device'; every card must")
    check_links(name, text)
    return name, text.strip()


def build_readme(card_text, gate):
    with open(TEMPLATE, encoding="utf-8") as f:
        front, body = split_front_matter(f.read())
    if front is None:
        die("release/huggingface/README.template.md has no front matter")
    if body.count(PLACEHOLDER) != 1:
        die(f"the template body must hold {PLACEHOLDER} exactly once")
    if front.count(GATE_PLACEHOLDER) != 1:
        die(f"the template front matter must hold {GATE_PLACEHOLDER} exactly once")
    front = front.replace(GATE_PLACEHOLDER, GATE_NOTES[gate])
    return (front + body.replace(PLACEHOLDER, card_text)).replace("\r\n", "\n").rstrip("\n") + "\n"


def check_license():
    if not os.path.isfile(LICENSE):
        die("no LICENSE at the root of the repository")
    with open(LICENSE, encoding="utf-8") as f:
        head = f.read(4000)
    if "Proprietary" not in head or "Required Notice:" not in head:
        die("LICENSE is not the proprietary rAidiology Software License with its Required Notice line")


def collect_weights(specs, include, tensors_only=False):
    """Walk each weights folder (a --weights-dir value: DIR, or NAME=DIR) and pick its files. Each file goes into the
    repository as <folder name>/<path inside the folder>, so two versions that share file names (fold0.pt) never clash.
    Returns (picked, left_behind): picked is a sorted list of (path in the repository, source file) and left_behind is
    how many other files were passed over."""
    for pattern in include:
        if not pattern.lower().endswith(WEIGHT_SUFFIXES):
            die(f"--include {pattern}: only patterns ending in {', '.join(WEIGHT_SUFFIXES)} can be added this way")
    base = tuple(p for p in FOLDER_PATTERNS if not (tensors_only and p.endswith(".pt")))
    patterns = tuple(p.lower() for p in base + tuple(include))
    chosen, seen, left_behind = [], {}, 0
    for spec in specs:
        name, sep, folder = spec.partition("=")
        if not sep:
            folder = spec
            name = os.path.basename(os.path.abspath(folder))
        folder = os.path.abspath(folder)
        if not NAME.fullmatch(name) or name.lower() in RESERVED:
            die(f"'{name}' cannot be the name of a folder in the repository; write NAME=PATH to choose a name made of "
                "letters, digits, '.', '_' and '-'")
        if not os.path.isdir(folder):
            die(f"weights folder not found: {folder}")
        before = len(chosen)
        for top, dirs, files in os.walk(folder):
            dirs.sort()
            for f in sorted(files):
                low = f.lower()
                if not (low in CONFIG_NAMES or any(fnmatch.fnmatchcase(low, p) for p in patterns)):
                    left_behind += 1
                    continue
                src = os.path.join(top, f)
                if "partial" in low:
                    die(f"{src}: a partial checkpoint is not a release")
                rel = "/".join([name] + os.path.relpath(src, folder).split(os.sep))
                if rel.lower() in seen:
                    die(f"two files would both be {rel} ({seen[rel.lower()]} and {src}); give one folder another name "
                        "with NAME=PATH")
                if low.endswith(".json") and MACHINE_PATH.search(open(src, encoding="utf-8", errors="replace").read()):
                    die(f"{src}: holds a path on this machine; clean it before it goes into a release")
                seen[rel.lower()] = src
                chosen.append((rel, src))
        if len(chosen) == before:
            die(f"no weight files found under {folder}")
    # A config file goes out only beside a weight file in the same folder.
    weight_dirs = {rel.rsplit("/", 1)[0] for rel, _ in chosen if not rel.lower().endswith(".json")}
    for rel, _ in chosen:
        if rel.lower().endswith(".json") and rel.rsplit("/", 1)[0] not in weight_dirs:
            die(f"{rel}: a config file goes out only beside a weight file in the same folder")
    return sorted(chosen), left_behind


def stage(folder, readme, weights):
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "README.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(readme)
    shutil.copyfile(LICENSE, os.path.join(folder, "LICENSE"))
    for rel, src in weights:
        dst = os.path.join(folder, *rel.split("/"))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        try:
            os.link(src, dst)  # no second copy of a big file; removing the staging folder leaves the original alone
        except OSError:
            shutil.copy2(src, dst)


def show(folder):
    rels = []
    for top, _, files in os.walk(folder):
        rels += [os.path.relpath(os.path.join(top, f), folder).replace(os.sep, "/") for f in files]
    print(f"{'file':<52} {'size':>10}  sha256")
    for rel in sorted(rels):
        path = os.path.join(folder, *rel.split("/"))
        print(f"{rel:<52} {human(os.path.getsize(path)):>10}  {sha256_of(path)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("card", help="a card name: a file in release/cards/, with or without .md")
    ap.add_argument("--weights-dir", nargs="*", default=[], metavar="[NAME=]DIR",
                    help="version folders to take weights from; each keeps its name in the repository (NAME=DIR picks another)")
    ap.add_argument("--include", action="append", default=[], metavar="PATTERN",
                    help="also take weight files matching this name pattern from the folders (can repeat), for example 'chest-*.pt'")
    ap.add_argument("--tensors-only", action="store_true",
                    help="leave the pickled fold networks (fold0.pt ...) behind; send only .onnx and .safetensors files and the config file")
    ap.add_argument("--repo-id", help="the Hugging Face repository, as ORG/NAME (only its name is checked)")
    ap.add_argument("--push", action="store_true", help="refused: the models are never uploaded")
    ap.add_argument("--out", help="build the folder here (must be new or empty) and keep it; default is a temporary folder")
    a = ap.parse_args()

    if a.push:
        die("--push is refused: rAidiology's models are never put on Hugging Face or anywhere public (owner, 2026-12-25)")
    if a.repo_id and not REPO_ID.fullmatch(a.repo_id):
        die("--repo-id must look like ORG/NAME")
    if a.include and not a.weights_dir:
        die("--include only makes sense with --weights-dir")

    check_license()
    card, card_text = read_card(a.card)
    gate = gate_for(card)
    check_repo_name(card, gate, a.repo_id)
    readme = build_readme(card_text, gate)
    weights, left_behind = collect_weights(a.weights_dir, a.include, a.tensors_only)

    if a.out:
        out = os.path.abspath(a.out)
        if os.path.exists(out) and os.listdir(out):
            die(f"{out} is not empty")
        temp = None
    else:
        temp = tempfile.mkdtemp(prefix="raidiology-hf-")
        out = os.path.join(temp, card)
    try:
        stage(out, readme, weights)
        print(f"card: {card}    target: {a.repo_id or '(no --repo-id given)'}    folder: {out}")
        if not weights:
            print("note: no weights folder given; the folder holds only README.md and LICENSE")
        else:
            print(f"left behind: {left_behind} other file(s) in the weights folders (logs, scores, scratch networks, anything not named above)")
        show(out)
        print("\nBuilt on this computer only. Nothing was uploaded.")
    finally:
        if temp:
            shutil.rmtree(temp, ignore_errors=True)


if __name__ == "__main__":
    main()

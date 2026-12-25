"""Where a model's weights are, for everything that looks for them: the local launcher, the two X-ray readers
and the MCP server. Standard library only, as the launcher is.

Two places, the project's own models/ first, then the Models folder beside it (core.paths.MODELS). In either:
  <key>/              the files on their own, as reading/local/README.md says; meta.json says which version
  <key>/v<N>/         one folder a version
  <key>-v<N>/         as this repository names them
"""
import json
import os
import re

from core import paths

ROOT = paths.ROOT
# The names a model's folder goes by, its key in reading/local/models.json first.
NAMES = {
    "chest-xray": ("chest-xray", "chest-reader"),
    "ct-segmenter": ("ct-segmenter",),
    "disc-grader": ("disc-grader",),
    "fracture-detector": ("fracture-detector", "xray-fracture-detector"),
    "lung-nodules": ("lung-nodules", "nodule-det"),
    "mammography": ("mammography", "mammo"),
    "spine-xray-corners": ("spine-xray-corners", "corners"),
}
FILES = (".safetensors", ".onnx", ".pt", ".xml")


def _folders(path):
    """(name, path) of the folders in `path`, or nothing when there is no such folder."""
    try:
        names = sorted(os.listdir(path))
    except (OSError, ValueError):
        return []
    return [(n.lower(), os.path.join(path, n)) for n in names if os.path.isdir(os.path.join(path, n))]


def _said_version(folder):
    """The version a folder's meta.json names, or None."""
    try:
        with open(os.path.join(folder, "meta.json"), encoding="utf-8") as f:
            return int(json.load(f)["version"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def candidates(key):
    """(version or None, folder) for every folder that may hold `key`'s weights."""
    names = NAMES.get(key, (key,))
    out = []
    for home in (os.path.join(ROOT, "models"), paths.MODELS):
        for entry, path in _folders(home):
            for name in names:
                if entry == name:
                    out.append((_said_version(path), path))
                    out += [(int(sub[1:]), p) for sub, p in _folders(path) if re.fullmatch(r"v\d+", sub)]
                elif entry.startswith((name + "-", name + "_")):
                    m = re.fullmatch(r"v(\d+)", entry[len(name) + 1:])
                    out.append((int(m.group(1)) if m else None, path))
    return out


def has_weights(folder):
    try:
        return any(n.lower().endswith(FILES) for n in os.listdir(folder))
    except (OSError, ValueError):
        return False


def find(key, version, ready=has_weights):
    """The folder holding that version: the first that is `ready`, else the first there is, else None."""
    there = [f for v, f in candidates(key) if v == version]
    return next((f for f in there if ready(f)), there[0] if there else None)


def newest(key, ready=has_weights):
    """The `ready` folder of the highest version, by number (v216 is after v99), or None."""
    for _, folder in sorted(candidates(key), key=lambda c: -1 if c[0] is None else c[0], reverse=True):
        if ready(folder):
            return folder
    return None


# The fracture pair reading/xray/fracture_reader.py reads with: installed means both of these, whole.
PAIR = (140, 141)


def whole(folder):
    """A fold detector as the pair reader needs it: meta.json and five folds of one kind it can load."""
    return os.path.exists(os.path.join(folder, "meta.json")) and any(
        all(os.path.exists(os.path.join(folder, "fold%d%s" % (k, ext))) for k in range(5))
        for ext in (".safetensors", ".onnx"))


def installed(key):
    """Whether the model can be read with what is on this computer."""
    if key == "fracture-detector":
        return all(whole(find(key, v, whole) or "") for v in PAIR)
    return any(has_weights(folder) for _, folder in candidates(key))

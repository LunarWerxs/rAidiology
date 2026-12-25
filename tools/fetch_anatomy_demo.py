"""Download CC BY 4.0 male (BodyParts3D) and female (HuBMAP/BoneHub) chunks from
anaba5is/anatomy-studio into site/data/anatomy-demo/ for the local anatomy demo page.

Strictly excludes CC BY-SA / non-CC-BY add-ons (zanatomy-*, bp43-*).
Re-runs skip files that already exist with matching byte size.

Usage: python tools/fetch_anatomy_demo.py
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

BASE_URL = "https://raw.githubusercontent.com/anaba5is/anatomy-studio/main/public/models"
FALLBACK_BASE_URL = "https://anaba5is.github.io/anatomy-studio/models"
EXCLUDE_PREFIXES = ("zanatomy-", "bp43-")
EXCLUDED_SYSTEMS = {"reproductive", "pregnancy"}
EXCLUDED_PART_RE = re.compile(
    r"\b(penis|penile|testis|testicle|scrot|epididym|spermatic|seminal|prostate|"
    r"bulbourethral|corpus cavern|corpus spong|glans|prepuce|foreskin|"
    r"deferent duct|vas deferens|vagina|vulva|clitor|labia|ovary|uterus|uterine|"
    r"fallopian|cervicovaginal|mammary|nipple|areola|perineum|perineal|"
    r"bulbospongios|ischiocavernos|cremaster|anus|anal|rectum)\b",
    re.IGNORECASE,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "site" / "data" / "anatomy-demo"


def fetch_bytes(rel_path: str, timeout: int = 60) -> bytes:
    last_err: Exception | None = None
    for base in (BASE_URL, FALLBACK_BASE_URL):
        url = f"{base}/{rel_path}"
        req = urllib.request.Request(url, headers={"User-Agent": "rAidiology-anatomy-demo/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc
    raise RuntimeError(f"Failed to download {rel_path}: {last_err}")


def chunk_filename(chunk: dict) -> str:
    gz = chunk.get("gzip") or f"{chunk['url']}.gz"
    return os.path.basename(gz)


def is_allowed_chunk(chunk: dict, is_male: bool) -> bool:
    name = chunk_filename(chunk)
    if is_male and any(name.startswith(p) for p in EXCLUDE_PREFIXES):
        return False
    return True


def filter_manifest(raw: dict, is_male: bool) -> tuple[dict, list[dict]]:
    old_chunks = raw.get("chunks", [])
    kept_chunks: list[dict] = []
    remap: dict[int, int] = {}

    for old_idx, ch in enumerate(old_chunks):
        if is_allowed_chunk(ch, is_male):
            fname = chunk_filename(ch)
            remap[old_idx] = len(kept_chunks)
            kept_chunks.append({
                "url": fname,
                "gzip": fname,
                "bytes": ch["bytes"],
                "gzipBytes": ch["gzipBytes"],
            })

    kept_parts: list[dict] = []
    kept_part_ids: set[str] = set()
    for p in raw.get("parts", []):
        if p.get("system") in EXCLUDED_SYSTEMS or EXCLUDED_PART_RE.search(p.get("name") or ""):
            continue
        old_idx = p.get("chunk")
        if old_idx in remap:
            np = dict(p)
            np["chunk"] = remap[old_idx]
            kept_parts.append(np)
            kept_part_ids.add(p["id"])

    kept_concepts: list[dict] = []
    for c in raw.get("concepts", []):
        elems = [e for e in c.get("elements", []) if e in kept_part_ids]
        if elems:
            nc = dict(c)
            nc["elements"] = elems
            kept_concepts.append(nc)

    filtered = {
        "version": raw.get("version"),
        "sex": raw.get("sex"),
        "source": raw.get("source"),
        "scope": raw.get("scope"),
        "chunks": kept_chunks,
        "parts": kept_parts,
        "concepts": kept_concepts,
    }
    return filtered, kept_chunks


def download_chunk(ch: dict) -> tuple[str, int, str]:
    fname = ch["gzip"]
    expected = int(ch["gzipBytes"])
    dest = OUT_DIR / fname
    if dest.exists() and dest.stat().st_size == expected:
        return fname, expected, "cached"

    data = fetch_bytes(fname, timeout=90)
    if len(data) != expected:
        raise RuntimeError(f"Size mismatch for {fname}: got {len(data)}, expected {expected}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(dest)
    return fname, len(data), "downloaded"


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jobs: list[tuple[str, str, bool]] = [
        ("atlas.json", "atlas-male-ccby.json", True),
        ("atlas-female.json", "atlas-female-ccby.json", False),
    ]

    all_chunks: dict[str, dict] = {}
    for remote_name, local_name, is_male in jobs:
        print(f"Fetching manifest {remote_name}...")
        raw = json.loads(fetch_bytes(remote_name).decode("utf-8"))
        filtered, kept = filter_manifest(raw, is_male)
        out_path = OUT_DIR / local_name
        out_path.write_text(json.dumps(filtered, separators=(",", ":")), encoding="utf-8")
        total_mb = sum(c["gzipBytes"] for c in kept) / (1024 * 1024)
        print(f"  -> {local_name}: {len(kept)} chunks, {len(filtered['parts'])} parts, {total_mb:.1f} MB gzipped")
        for ch in kept:
            all_chunks[ch["gzip"]] = ch

    print(f"Downloading/verifying {len(all_chunks)} unique CC BY 4.0 chunks...")
    done = 0
    total_bytes = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(download_chunk, ch): fname for fname, ch in all_chunks.items()}
        for fut in concurrent.futures.as_completed(futs):
            fname, nbytes, status = fut.result()
            done += 1
            total_bytes += nbytes
            if done % 5 == 0 or done == len(all_chunks) or status == "downloaded":
                print(f"  [{done:2d}/{len(all_chunks)}] {status:10s} {fname} ({nbytes / (1024 * 1024):.2f} MB)")

    print(f"Done. {len(all_chunks)} chunks verified ({total_bytes / (1024 * 1024):.1f} MB total) in {OUT_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

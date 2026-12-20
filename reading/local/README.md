# Run rAidiology on your own computer

`launcher.py` serves the `site/` pages and a small control page at `/launcher/` on this computer only
(127.0.0.1). It uses only the Python standard library (3.9+) and never sends anything anywhere.

## Start it

For researchers. From the repository root:

```
python reading/local/launcher.py
```

It serves the site on 127.0.0.1 and lists the research models. Your browser opens at the control page.

## Flags

- `--port N`: use port N (default 8765, or the next free port up to 8799)
- `--no-browser`: do not open the browser (also `RAIDIOLOGY_NO_BROWSER=1`)
- `--exit-after SECONDS`: stop by itself after that long

## Status

`GET /launcher/api/status` returns JSON: `version`, `python`, `os`, `gpu` (true if `nvidia-smi` exists; no
GPU code is run), `disk_free_bytes`, and `models` (from `models.json`, each with `installed`).
`POST /launcher/api/stop` stops it, only from this page.

## Weights

All seven AI research models are proprietary and require an active paid recurring subscription at [https://github.com/LunarWerxs/rAidiology/blob/main/COMMERCIAL-LICENSE.md](https://github.com/LunarWerxs/rAidiology/blob/main/COMMERCIAL-LICENSE.md). No free downloadable weights are published. Licensed copies go in `models/<key>/` inside the project
folder (a `.safetensors`, `.onnx` or `.pt` file). Keys are listed in `models.json`.

Not a medical device. For education and research.

# Attempt 4: note on the files after the one-folder move (2026-11-09)

PREREG.json and result.json are unchanged. Their hashes name the bytes of commit `ebc1cbb`, and that is still checkable:

    python tools/synthlab4/check_record.py

The script reads each hashed path with `git show ebc1cbb:<path>` (lab_core.py: `bce7721c`, see below) and prints OK or BAD per file.

What changed since the record was written:

- The working copies of `tools/synthlab4/lab4.py` and `probe4.py` changed: the imports now come from this folder, the sweep uses the grouped plan (`lab_core.sweep_jobs`), and `all` refuses to start when the 1-minute load is above the CPU count (`--allow-busy` overrides). `lung_world4.py` is byte-identical.
- The earlier modules (`lab.py`, `lab_core.py`, `lung_world.py`, `lung_world2.py`, `lung_world2b.py`, `lab2b.py`, `lung_world3.py`, `lab3.py`) moved from `tools/synthlab*/` into `tools/synthlab4/` with the same bytes (`git mv`), except `lab_core.py`, which only gained the `refuse_if_busy` function (check_record.py confirms the change is insertions only).
- The old folders `tools/synthlab`, `synthlab2`, `synthlab2b`, `synthlab3` are deleted. Their history is at `ebc1cbb` (and earlier).

Facts the record check surfaced:

- PREREG's `lab_core.py` hash (`febd82...`) is the version at commit `bce7721c`, not `ebc1cbb`. Commits `fa16a2a6` (timing record) and `5cf66f6` (grouped sweep) changed that file after PREREG was written (01:09Z), and `ebc1cbb` carries both. The attempt-4 sweep used lab4's own chunked plan, not `sweep_jobs` (verified in the code at `ebc1cbb`). Which lab_core bytes the run loaded is not recorded here; check_record.py checks the hash against `bce7721c`, where it matches.
- The `all` command's own PREREG check (`check_prereg`) compares every file in the folder. After the move, it refuses on this layout, by design: the locked record no longer matches the folder. The record is checked by check_record.py instead, and any new run needs a new pre-registration.

- Retired on 2026-11-09 (owner: "terminate that concept and focus more on your predictor"): its one fresh lead, idea 203, was not kept on real scans (0.760 against 0.823 CPM, fold 0). The code (tools/synthlab4) was removed in the commit after 9c0df765; check out 9c0df765 to rerun check_record.py.

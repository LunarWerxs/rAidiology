"""shrinkcheck2 reads the public dataset from RAIDIOLOGY_PUBLIC when it is set.

The script runs its checks at import, so the one assignment that names the folder is read from the
source tree and evaluated on its own. The default stays the path it always used.
"""
import ast
import os
from pathlib import Path

SOURCE = Path(__file__).resolve().parent / "shrinkcheck2.py"
DEFAULT = "D:/NEWProjects/active/rAidiology/Datasets/public"


def _public_path_expression():
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "PUB" for t in node.targets):
            return compile(ast.Expression(node.value), str(SOURCE), "eval")
    raise AssertionError("no PUB assignment in shrinkcheck2.py")


def test_public_dataset_folder_comes_from_the_environment(monkeypatch, tmp_path):
    expr = _public_path_expression()
    monkeypatch.setenv("RAIDIOLOGY_PUBLIC", str(tmp_path))
    assert eval(expr, {"os": os}) == str(tmp_path)
    monkeypatch.delenv("RAIDIOLOGY_PUBLIC")
    assert eval(expr, {"os": os}) == DEFAULT

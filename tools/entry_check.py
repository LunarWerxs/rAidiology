"""Refuse two ways a script's real run dies or does nothing while its selftest passes.

1. A script that defines main() at the top level and never calls it there. Found 2026-10-13: a builder wrote
   modalities/spine_xray/eval/slip_rebuild.py with a full main() and no `if __name__ == "__main__": main()`. Its
   selftest and its real run (idea 148) both "exited 0" in seconds and printed nothing, so a check that reads only the
   exit code passed a script that never ran.
2. A call on a ledger run (core/ledger.py's Run: a name bound by `with ledger.run(...) as X`, or `led`) that its
   method's signature refuses: an argument name it does not take, a `**` spread into a method with no **kwargs, or too
   many positional arguments. Found 2026-10-13 04:44: 47e3386 closed grader.py's settings dict one item early, so
   `led.settings_from({...}, **{"cfg.x": ...})` died in the CLI's train path 20 seconds into idea 151's card run; the
   selftest never runs that path. The signatures are read from core/ledger.py's source, not imported.

cycle.py runs this on every land that changes a Python file under the repo's code folders (.claude/cycle.json, unit
"entry").

    python tools/entry_check.py FILE...      exit 1 and a line per defect
    python tools/entry_check.py --selftest
"""
import ast
import os
import sys

LEDGER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "core", "ledger.py")


def never_called(path, tree=None):
    """True when the module defines a top-level main() and no top-level statement calls it."""
    if tree is None:
        with open(path, encoding="utf-8") as f:
            tree = ast.parse(f.read(), path)
    if not any(isinstance(n, ast.FunctionDef) and n.name == "main" for n in tree.body):
        return False
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        for c in ast.walk(n):
            if isinstance(c, ast.Call) and isinstance(c.func, ast.Name) and c.func.id == "main":
                return False
    return True


def run_methods(ledger_path=LEDGER):
    """{public method of class Run: (positional names after self, keyword-only names, takes *args, takes **kwargs)}."""
    with open(ledger_path, encoding="utf-8") as f:
        tree = ast.parse(f.read(), ledger_path)
    for n in tree.body:
        if isinstance(n, ast.ClassDef) and n.name == "Run":
            out = {}
            for m in n.body:
                if isinstance(m, ast.FunctionDef) and not m.name.startswith("_"):
                    a = m.args
                    out[m.name] = ([p.arg for p in a.posonlyargs + a.args][1:], [p.arg for p in a.kwonlyargs],
                                   a.vararg is not None, a.kwarg is not None)
            return out
    raise SystemExit("entry_check: no class Run in %s" % ledger_path)


def ledger_misuse(path, methods, tree=None):
    """[(line, text)] for each call on a ledger run that its method's signature refuses."""
    if tree is None:
        with open(path, encoding="utf-8") as f:
            tree = ast.parse(f.read(), path)
    names = {"led"}
    for n in ast.walk(tree):
        if isinstance(n, (ast.With, ast.AsyncWith)):
            for it in n.items:
                c = it.context_expr
                if (isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute) and c.func.attr == "run"
                        and isinstance(c.func.value, ast.Name) and c.func.value.id == "ledger"
                        and isinstance(it.optional_vars, ast.Name)):
                    names.add(it.optional_vars.id)

    def is_run(e):      # a run's name, or a chained call on one (number, setting and the rest return the run)
        if isinstance(e, ast.Name):
            return e.id in names
        return (isinstance(e, ast.Call) and isinstance(e.func, ast.Attribute) and e.func.attr in methods
                and is_run(e.func.value))

    bad = []
    for c in ast.walk(tree):
        if not (isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute) and c.func.attr in methods
                and is_run(c.func.value)):
            continue
        pos, kwonly, varargs, varkw = methods[c.func.attr]
        what = "%s()" % c.func.attr
        if not varargs and not any(isinstance(a, ast.Starred) for a in c.args) and len(c.args) > len(pos):
            bad.append((c.lineno, "%s takes %d positional argument(s), the call gives %d" % (what, len(pos), len(c.args))))
        for k in c.keywords:
            if k.arg is None and not varkw:
                bad.append((c.lineno, "%s takes no **kwargs, the call spreads ** into it" % what))
            elif k.arg is not None and not varkw and k.arg not in pos + kwonly:
                bad.append((c.lineno, "%s has no argument %r" % (what, k.arg)))
    return bad


def check(path, methods):
    """The lines entry_check prints for one file."""
    with open(path, encoding="utf-8") as f:
        tree = ast.parse(f.read(), path)
    out = []
    if never_called(path, tree):
        out.append("%s defines main() and never calls it: add `if __name__ == \"__main__\": main()`" % path)
    for line, text in ledger_misuse(path, methods, tree):
        out.append("%s:%d: a ledger run's %s (core/ledger.py's Run)" % (path, line, text))
    return out


def selftest():
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        cases = {"guarded.py": ("def main():\n    pass\n\n\nif __name__ == '__main__':\n    main()\n", False),
                 "bare_call.py": ("def main():\n    pass\n\n\nmain()\n", False),
                 "library.py": ("def helper():\n    pass\n", False),
                 "forgotten.py": ("def main():\n    pass\n", True),
                 "inner_only.py": ("def main():\n    pass\n\n\ndef run():\n    main()\n", True)}
        for name, (text, want) in cases.items():
            p = os.path.join(tmp, name)
            with open(p, "w", encoding="utf-8") as f:
                f.write(text)
            assert never_called(p) == want, "%s: got %s" % (name, not want)
        lp = os.path.join(tmp, "ledger.py")
        with open(lp, "w", encoding="utf-8") as f:
            f.write("class Run:\n    def number(self, key, value, unit=''):\n        return self\n\n"
                    "    def settings_from(self, mapping):\n        return self\n\n    def _save_open(self):\n        pass\n")
        methods = run_methods(lp)
        assert methods == {"number": (["key", "value", "unit"], [], False, False),
                           "settings_from": (["mapping"], [], False, False)}, methods
        calls = {  # tonight's grader.py line, then the fixed one
                 "spread.py": ("with ledger.run('g', 'n') as led:\n    led.settings_from({'a': 1}, **{'cfg.x': 2})\n", 1),
                 "merged.py": ("with ledger.run('g', 'n') as led:\n    led.settings_from({'a': 1, **{'cfg.x': 2}})\n", 0),
                 "chained.py": ("with ledger.run('g', 'n') as r:\n    r.number('a', 1).number('b', 2, unit='s', bad=3)\n", 1),
                 "too_many.py": ("def f(led):\n    led.number('a', 1, '', 'extra')\n", 1),
                 "starred.py": ("def f(led, xs):\n    led.number(*xs)\n", 0),
                 "other.py": ("def f(net):\n    net.number('a', 1, 2, 3, 4)\n", 0)}
        for name, (text, want) in calls.items():
            p = os.path.join(tmp, name)
            with open(p, "w", encoding="utf-8") as f:
                f.write(text)
            got = ledger_misuse(p, methods)
            assert len(got) == want, "%s: got %s" % (name, got)
    assert "settings_from" in run_methods() and "number" in run_methods(), "core/ledger.py's Run has moved"
    print("entry_check selftest OK")


def main():
    args = sys.argv[1:]
    if args == ["--selftest"]:
        selftest()
        return 0
    methods = run_methods()
    bad = []
    for p in args:
        if p.endswith(".py") and os.path.exists(p):    # a deleted file passes
            bad += check(p, methods)
    for line in bad:
        print(line)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

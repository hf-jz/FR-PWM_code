#!/usr/bin/env python3
"""Scan the package for text that belongs to the writing process rather than the physics.

Reports, per file and line, four kinds of leftover: pointers to documents that only exist
on the authors' machines (a planning file, an internal report chapter, an engineering
closure id), connectors and filler typical of drafted prose (em dash, session markers,
assistant names), banner comments, and dotted section numbers that mean nothing to a reader.

Run it from the package root:

    python3 tools/trace_scan.py            # exit status 1 if anything is reported
    python3 tools/trace_scan.py --selftest

Deliberately not a linter: a clean run means the text does not name the process, nothing
about the physics being checked. Exemptions are the en dash in a numeric range, an em dash
used as an empty table cell, and an ASCII `--` in a command line.
"""
import os
import re
import sys

MARKERS = re.compile(
    r"plan_eval\d+|intelligence_stack|报告\s*\d+|main\.pdf|附录\s*[ABC]|FEC-0\d|P[012]-\d+|\b2\.[12]\.[0-9]\b"
)
TOOLS = re.compile(r"chatgpt|claude|copilot|as an ai|language model", re.I)
SESSION = re.compile(r"ponytail|as requested|per the review|per your request|the user asked|it is worth noting", re.I)
BANNER = re.compile(r"^\s*#\s*[-=*#_]{4,}")
EM = "\u2014"
SKIP_DIRS = {".git", "__pycache__", "build", ".pytest_cache"}


def prose_lines(path, text):
    """Yield (lineno, line) for the lines that are comment or docstring, plus the file's own text."""
    quoted = False
    for i, line in enumerate(text.split("\n"), 1):
        triple = line.count('"""') + line.count("'''")
        is_prose = quoted or triple > 0 or "#" in line
        yield i, line, is_prose
        if triple % 2:
            quoted = not quoted


def scan(path):
    text = open(path, encoding="utf-8").read()
    hits = []
    for i, line, is_prose in prose_lines(path, text):
        if MARKERS.search(line):
            hits.append((i, "marker", line.strip()[:110]))
        elif TOOLS.search(line) or SESSION.search(line):
            hits.append((i, "process", line.strip()[:110]))
        elif BANNER.match(line):
            hits.append((i, "banner", line.strip()[:110]))
        elif is_prose and EM in line:
            hits.append((i, "dash", line.strip()[:110]))
    return hits


def selftest():
    import tempfile
    sample = (
        '# ---- banner of the sort a tool writes\n'
        'plan_eval09151707 and 报告 17 章\n'
        'x = "a \u2014 b"\n'          # em dash inside code is not reported
        '"""prose with \u2014 a connector"""\n'
        '# W27+\u2013W45+ range, kept\n'
    )
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as fh:
        fh.write(sample)
        tmp = fh.name
    kinds = [k for _, k, _ in scan(tmp)]
    os.unlink(tmp)
    assert kinds == ["banner", "marker", "dash"], kinds
    print("selftest ok:", kinds)


def main(argv):
    if "--selftest" in argv:
        selftest()
        return 0
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    total, files = 0, 0
    for dp, dirs, fs in os.walk(root):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for f in sorted(fs):
            if not f.endswith((".py", ".md")):
                continue
            p = os.path.join(dp, f)
            if os.path.abspath(p) == os.path.abspath(__file__):
                continue          # the scanner necessarily spells the patterns it looks for
            hits = scan(p)
            if hits:
                files += 1
                for i, kind, line in hits:
                    print("%s:%d  %-7s %s" % (os.path.relpath(p, root), i, kind, line))
                total += len(hits)
    print("\n%d lines in %d files" % (total, files))
    return 1 if total else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

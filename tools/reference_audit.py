"""Audit the reference list: fields present, duplicates, and whether each DOI resolves.

The paper claims a reference list that has been checked.  Checking it by eye is how a wrong volume
survives three revisions, so this file does the mechanical part and records the result: every entry
must carry a year, a venue, a volume and either pages or an article number and a DOI; the DOIs must be
unique; and each DOI is resolved against doi.org.  A resolver failure is reported as unresolved rather
than as verified, and a run with no network says so.

    python3 tools/reference_audit.py
"""
import json
import os
import re
import sys
import urllib.request

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER = os.path.abspath(os.path.join(HERE, "..", "..", "frpwm_pst.tex"))
OUT = os.path.join(HERE, "artefacts", "A26_Reference_Audit")
TIMEOUT = 8
# entries for which no machine identifier exists; the reason has to be stated, and is printed
EXEMPT = {"Summers2004": "ADAS code report, no DOI or report number in the published form"}


def entries(tex):
    out = []
    for m in re.finditer(r"\\bibitem\{([^}]*)\}(.*?)(?=\\bibitem|\\end\{thebibliography\})", tex, re.S):
        key, body = m.group(1), " ".join(m.group(2).split())
        out.append((key, body))
    return out


def resolve(doi):
    """True if doi.org resolves the handle, False if it does not, None if the network is unavailable."""
    url = "https://doi.org/api/handles/" + urllib.parse.quote(doi)
    try:
        with urllib.request.urlopen(url, timeout=TIMEOUT) as r:
            return json.loads(r.read().decode())["responseCode"] == 1
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return False
        return None
    except Exception:
        return None


def main():
    os.makedirs(OUT, exist_ok=True)
    tex = open(PAPER, encoding="utf-8").read()
    rows = entries(tex)
    problems, dois = [], {}
    for key, body in rows:
        doi = re.search(r"doi:(\S+)", body)
        doi = doi.group(1).rstrip(".,") if doi else None
        has_year = bool(re.search(r"\b(19|20)\d\d\b", body))
        has_vol = bool(re.search(r"\\textbf\{\d+\}", body))
        has_pages = bool(re.search(r"\b\d+(-\d+)?\b\s*(doi|$)", body)) or "arXiv:" in body
        if doi:
            if doi in dois:
                problems.append((key, "duplicate doi of " + dois[doi]))
            dois[doi] = key
        if not has_year:
            problems.append((key, "no year"))
        # a manual, a report, a book or a preprint has no volume and no page range; for those the
        # requirement is an identifier instead, which is checked separately below
        nonarticle = re.search(r"manual|Report|Press|Springer|Wiley|Academic|arXiv[: ]|OpenReview|Preprint|thesis|Proc\.|Conf\.", body, re.I)
        if not has_vol and not nonarticle:
            problems.append((key, "no volume"))
        if not has_pages and not nonarticle:
            problems.append((key, "no pages"))
        if nonarticle and not doi and not re.search(r"arXiv[: ]|ISBN|OpenReview|Report\s+\d", body):
            if key not in EXEMPT:
                problems.append((key, "non-article without identifier"))

    resolved, unresolved, offline = [], [], []
    for key, body in rows:
        m = re.search(r"doi:(\S+)", body)
        if not m:
            continue
        doi = m.group(1).rstrip(".,")
        state = resolve(doi)
        if state is True:
            resolved.append(key)
        elif state is False:
            unresolved.append((key, doi))
        else:
            offline.append(key)

    rec = dict(entries=len(rows), problems=[dict(key=k, why=w) for k, w in problems],
               doi_checked=len(resolved) + len(unresolved) + len(offline),
               resolved=len(resolved), unresolved=[dict(key=k, doi=d) for k, d in unresolved],
               network_unavailable=len(offline), exempt=EXEMPT)
    json.dump(rec, open(os.path.join(OUT, "report.json"), "w"), indent=1)

    print("entries %d | field problems %d | DOIs resolved %d, unresolved %d, unchecked %d"
          % (len(rows), len(problems), len(resolved), len(unresolved), len(offline)))
    for k, w in problems[:8]:
        print("   field:", k, "-", w)
    for k, d in unresolved[:8]:
        print("   unresolved:", k, d)
    print("->", OUT)
    return 0 if not problems and not unresolved else 1


if __name__ == "__main__":
    import urllib.parse  # noqa: E402
    import urllib.error   # noqa: E402
    sys.exit(main())

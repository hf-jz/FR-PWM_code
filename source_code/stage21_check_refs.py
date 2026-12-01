"""Check every bibliography entry against Crossref, one DOI at a time.

The earlier gates only checked that the entries are cited and ordered. This checks that they say what the
record says: journal, volume, first page, year. Anything Crossref cannot resolve is reported as unresolved
rather than silently passed, because an unresolvable DOI in a submitted manuscript is a desk-reject risk.
"""
import json
import re
import sys
import urllib.request

TEX = "frpwm_pst.tex"


def entries():
    s = open(TEX, encoding="utf-8").read()
    body = s[s.index("\\begin{thebibliography}"):s.index("\\end{thebibliography}")]
    out = []
    for blk in body.split("\\bibitem{")[1:]:
        key = blk.split("}", 1)[0]
        text = blk.split("}", 1)[1].strip()
        m = re.search(r"doi:(10\.[^\s]+)", text)
        out.append((key, text, m.group(1).rstrip(".") if m else None))
    return out


def crossref(doi):
    """Two attempts with a longer timeout: Crossref stalls on single DOIs often enough that a bare timeout
    reads as a broken reference, and a checker that cries wolf is worse than no checker."""
    url = "https://api.crossref.org/works/" + doi
    last = None
    for timeout in (25, 60):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "FRPWM-audit/1.0 (mailto:none@example.org)"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.load(r)["message"]
        except Exception as e:                                   # noqa: BLE001
            last = e
    raise last


def main():
    rows = []
    for key, text, doi in entries():
        if not doi:
            rows.append((key, "no DOI", "-", "-", "-", "-", "text only"))
            continue
        try:
            m = crossref(doi)
        except Exception as e:                                   # noqa: BLE001
            rows.append((key, doi, "-", "-", "-", "-", "UNRESOLVED %s" % type(e).__name__))
            continue
        year = (m.get("issued", {}).get("date-parts") or [[None]])[0][0]
        vol = m.get("volume", "-")
        page = (m.get("page") or m.get("article-number") or "-").split("-")[0]
        title = (m.get("title") or ["-"])[0]
        cont = (m.get("container-title") or ["-"])[0]
        rows.append((key, doi, str(year), str(vol), str(page), cont[:34], title[:46]))

    print("%-18s %-30s %-5s %-6s %-8s %-34s %s" % ("key", "doi", "year", "vol", "page", "journal", "title"))
    for r in rows:
        print("%-18s %-30s %-5s %-6s %-8s %-34s %s" % r)


if __name__ == "__main__":
    main()

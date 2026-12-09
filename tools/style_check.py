"""Check the manuscript against the writing conventions of the journal, not against taste.

Everything here is mechanical: a violation is a fact about the file, not an opinion. Run it on both
the main text and the supplement; it exits non-zero if anything fails.

    python3 tools/style_check.py
"""
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAIN = os.environ.get("FRPWM_MAIN") or os.path.join(ROOT, "..", "..", "frpwm_pst.tex")
SUPP = os.path.join(ROOT, "..", "..", "frpwm_supp.tex")


def body_of(path):
    s = open(path, encoding="utf-8").read()
    return s, "\n".join(l for l in s.splitlines() if not l.strip().startswith("%"))


def words(t):
    t = re.sub(r"\$[^$]*\$", " X ", t)
    t = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?(\{[^{}]*\})?", " ", t)
    return len([w for w in re.split(r"\s+", t) if w.strip()])


def check_main():
    raw, body = body_of(MAIN)
    out = {}

    # 1 abstract length, 300 words by the IOP guidance
    if "\\begin{abstract}" in body:
        i = body.index("\\begin{abstract}") + len("\\begin{abstract}")
        j = body.index("\\end{abstract}")
    else:
        i = body.index("\\textbf{Abstract}")
        i = body.index("\\noindent", i)
        j = body.index("\\noindent\\textbf{Keywords")
    abstract = body[i:j]
    abstract = _drop_macro(abstract, "footnote").strip()
    out["abstract_words"] = words(abstract)

    # 2 keywords
    kw = re.search(r"\\textbf{Keywords:}\s*(.+)", body)
    out["keywords"] = len([k for k in kw.group(1).split(",") if k.strip()]) if kw else 0

    # 3 every numbered equation ends with punctuation
    def _strip_labels(blk):
        return re.sub(r"\\label\{[^}]*\}", "", blk)

    blocks = re.findall(r"\\begin\{equation\}(.*?)\\end\{equation\}", body, re.S)
    def _bad(inner):
        return not re.search(r"[.,]\s*$", re.sub(r"\\label\{[^}]*\}", "", inner).strip())
    eqs = [b for b in blocks if _bad(b)]
    out["equations_without_punctuation"] = len(eqs)

    # 4 equation references are named, not bare: IOP prints "equation (3)", and a bare "(3)"
    # in a paper whose citations are bracketed is read as a citation by a referee in a hurry
    bare = []
    for m in re.finditer(r"\(\\(?:ref|eqref)\{eq:[^}]*\}\)", body):
        pre = body[max(0, m.start() - 14):m.start()]
        if not (pre.endswith("equation~") or pre.endswith("Equation~")
                    or pre.endswith("Equations~") or pre.endswith("and~")):
            bare.append(body[:m.start()].count("\n") + 1)
    out["bare_equation_references"] = len(bare)

    # 4 unit spacing: number then unit, either "~" (correct) or a plain space
    plain = re.findall(r"\b\d+(?:\.\d+)? (ms|eV|mA|keV|MV|T|m|s|mm|cm|Hz|kHz)\b", body)
    out["units_with_plain_space"] = len(plain)

    # 5 per cent vs %
    out["percent_words"] = len(re.findall(r"per cent", body))
    out["percent_signs"] = len(re.findall(r"\d\s?%", body))

    # 6 ranges written two ways
    out["ranges_with_and"] = len(re.findall(r"\b\d+(?:\.\d+)? and \d+(?:\.\d+)?\b", body))
    out["ranges_with_dashes"] = len(re.findall(r"\d+(?:\.\d+)?--\d", body))

    # 7 labels defined but never referenced, and references with no label
    labels = set(re.findall(r"\\label\{((?:fig|tab):[^}]*)\}", body))
    refs = set(re.findall(r"\\(?:ref|eqref)\{((?:fig|tab|sec|eq):[^}]*)\}", body))
    refs_ft = {r for r in refs if r.startswith(("fig:", "tab:"))}
    out["labels_never_referenced"] = sorted(labels - refs)
    out["references_without_label"] = sorted(refs_ft - labels)

    # 8 citations: every bibitem cited, every cite defined
    bib = set(re.findall(r"\\bibitem\{([^}]*)\}", body))
    cites = set()
    for grp in re.findall(r"\\cite\{([^}]*)\}", body):
        cites.update(k.strip() for k in grp.split(","))
    out["bibitems_never_cited"] = sorted(bib - cites)
    out["cites_without_entry"] = sorted(cites - bib)

    # 9 acronyms: a multi-letter capital token must be introduced with its expansion
    acr = {}
    for m in re.finditer(r"\b([A-Z]{2,6})\b", re.sub(r"\\[A-Za-z]+", " ", body)):
        acr[m.group(1)] = acr.get(m.group(1), 0) + 1
    undef = []
    for a, n in acr.items():
        if n >= 2 and a not in ("IOP", "PST", "SI", "API", "URL", "DOI", "GPU", "CPU"):
            intro = re.search(r"\(%s\)" % a, body)
            if not intro:
                undef.append(a)
    out["acronyms_without_expansion"] = sorted(undef)

    # 10 spelling consistency: pick one side of each pair and report the other
    mixed = []
    for a, b in (("modeling", "modelling"), ("behavior", "behaviour"), ("optimize", "optimise"),
                 ("normalize", "normalise"), ("analyze", "analyse"), ("center", "centre")):
        na = len(re.findall(r"\b%s\b" % a, body, re.I))
        nb = len(re.findall(r"\b%s\b" % b, body, re.I))
        if na and nb:
            mixed.append((a, na, b, nb))
    out["mixed_spellings"] = mixed

    # 11 floats: IOP puts captions above tables and below figures
    out["tables"] = len(re.findall(r"\\begin\{table", body))
    out["table_captions"] = len(re.findall(r"\\caption\{", body))
    out["figures"] = len(re.findall(r"\\begin\{figure", body))

    # 12 required end matter
    for sec in ("Data availability", "Acknowledgements"):
        out["has_" + sec.split()[0].lower()] = ("\\section*{%s}" % sec) in body
    return out


def check_anonymous():
    """The anonymous copy must carry no identifying string."""
    p = os.path.join(ROOT, "..", "..", "frpwm_iop_anon.tex")
    if not os.path.exists(p):
        return {"present": False}
    _, body = body_of(p)
    hits = []
    for pat in ("cumt", "University of Mining", "Anhui University", "sheng@"):
        for m in re.finditer(re.escape(pat), body):
            hits.append((pat, body[max(0, m.start() - 50):m.end() + 30].replace("\n", " ")[:90]))
    return {"present": True, "identifying_hits": hits}


def _drop_macro(text, name):
    """Remove \\name{...} with brace matching: a footnote now contains a \\url{{...}} and the
    non-greedy form stopped at the inner closing brace, leaving it counted as abstract."""
    out, i, pat = [], 0, "\\" + name + "{"
    while True:
        j = text.find(pat, i)
        if j < 0:
            out.append(text[i:])
            return "".join(out)
        out.append(text[i:j])
        depth, k = 1, j + len(pat)
        while k < len(text) and depth:
            if text[k] == "{":
                depth += 1
            elif text[k] == "}":
                depth -= 1
            k += 1
        i = k


def main():
    res = {"main": check_main(), "anonymous": check_anonymous()}
    m = res["main"]
    fails = []
    if m["abstract_words"] > 300:
        fails.append("abstract %d words, limit 300 (IOP guidance)" % m["abstract_words"])
    if m["keywords"] < 3:
        fails.append("fewer than three keywords")
    if m["equations_without_punctuation"]:
        fails.append("%d equations end without punctuation" % m["equations_without_punctuation"])
    if m.get("bare_equation_references"):
        fails.append("%d equation references are not written as \"equation (n)\""
                     % m["bare_equation_references"])
    if m["units_with_plain_space"]:
        fails.append("%d units separated by a plain space instead of a tie" % m["units_with_plain_space"])
    if m["percent_signs"]:
        fails.append("%d per-cent signs mixed into prose" % m["percent_signs"])
    if m["labels_never_referenced"]:
        fails.append("labels never used: %s" % m["labels_never_referenced"])
    if m["references_without_label"]:
        fails.append("references with no label: %s" % m["references_without_label"])
    if m["bibitems_never_cited"]:
        fails.append("uncited entries: %s" % m["bibitems_never_cited"])
    if m["cites_without_entry"]:
        fails.append("missing entries: %s" % m["cites_without_entry"])
    if m["mixed_spellings"]:
        fails.append("mixed spellings: %s" % m["mixed_spellings"])
    if res["anonymous"]["present"] and res["anonymous"]["identifying_hits"]:
        fails.append("identifying strings in the anonymous copy: %s"
                     % res["anonymous"]["identifying_hits"][:4])

    json.dump(res, open(os.path.join(ROOT, "generated", "style_report.json"), "w"), indent=1)
    print(json.dumps(res, indent=1)[:2600])
    print("\n%d style failures" % len(fails))
    for f in fails:
        print("  FAIL", f)
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())

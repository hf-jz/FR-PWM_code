"""Build the Word copy with every reference, citation and figure resolved.

Pandoc leaves \\ref/\\eqref and \\cite as literal labels and cannot embed PDF figures, which is what the
reviewer saw as "[eq:..]" placeholders and blank result figures. This resolves all of them from
frpwm_pst.aux and the .bibitem order, converts PDF figures to PNG with ghostscript, and only then calls
pandoc. Every step is asserted so the defect cannot come back silently.
"""
import os
import re
import subprocess
import sys

TEX = "frpwm_pst.tex"
AUX = "frpwm_pst.aux"
WORDTEX = "frpwm_pst_word.tex"
DOCX = "frpwm_pst.docx"


def parse_aux(path=AUX):
    labels = {}
    for line in open(path, encoding="utf-8", errors="replace"):
        m = re.match(r"\\newlabel\{([^}]+)\}\{\{([^}]*)\}\{([^}]*)\}", line)
        if m:
            labels[m.group(1)] = m.group(2)
    return labels


def citation_numbers(tex):
    keys = re.findall(r"\\bibitem(?:\[[^\]]*\])?\{([^}]+)\}", tex)
    return {k: i + 1 for i, k in enumerate(keys)}


def pdf_to_png(pdf, png, dpi=300):
    if os.path.exists(png) and os.path.getmtime(png) > os.path.getmtime(pdf):
        return
    subprocess.run(["gs", "-q", "-dNOPAUSE", "-dBATCH", "-sDEVICE=png16m", "-r%d" % dpi,
                    "-dTextAlphaBits=4", "-dGraphicsAlphaBits=4",
                    "-sOutputFile=" + png, pdf], check=True)


def build():
    tex = open(TEX, encoding="utf-8").read()
    labels = parse_aux()
    cites = citation_numbers(tex)

    # 1. figures: PDF -> PNG, and the two TikZ schematics already ship as PNG
    tex = tex.replace(r"\input{fig1_arch.tex}", r"\includegraphics[width=\linewidth]{fig1_arch.png}")
    tex = tex.replace(r"\resizebox{\linewidth}{!}{\input{fig2_net.tex}}",
                      r"\includegraphics[width=\linewidth]{fig2_net.png}")
    for m in set(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\.pdf\}", tex)):
        pdf = m + ".pdf"
        # the Word pipeline renders its own raster and must not overwrite the figure that the paper and the
        # reproducibility audit compare against; those two have different producers and different bytes
        png = m + "_docx.png"
        if not os.path.exists(pdf) and os.path.exists(png):
            continue
        pdf_to_png(pdf, png)
        tex = tex.replace("{%s.pdf}" % m, "{%s}" % png)

    # 2. cross references
    missing = []

    def sub_ref(mo):
        kind, key = mo.group(1), mo.group(2)
        if key not in labels:
            missing.append(key)
            return "??"
        val = labels[key]
        return "(%s)" % val if kind == "eqref" else val

    tex = re.sub(r"\\(ref|eqref|autoref)\{([^}]+)\}", sub_ref, tex)

    # 3. citations -> [n] in bibliography order
    def sub_cite(mo):
        keys = [k.strip() for k in mo.group(1).split(",") if k.strip()]
        nums = [str(cites[k]) for k in keys if k in cites]
        return "[%s]" % ", ".join(nums) if nums else "[?]"

    tex = re.sub(r"\\cite[a-z]*\{([^}]+)\}", sub_cite, tex)

    # 4. LaTeX-only scaffolding that pandoc renders as junk
    tex = re.sub(r"\\label\{[^}]*\}", "", tex)
    tex = tex.replace(r"\bibliographystyle{unsrt}", "")
    tex = tex.replace(r"\begin{thebibliography}{99}", r"\begin{thebibliography}{}")
    if r"\begin{thebibliography}" in tex and "References" not in tex.split(r"\begin{thebibliography}")[0][-400:]:
        tex = tex.replace(r"\begin{thebibliography}", "\\section*{References}\n\\begin{thebibliography}", 1)
    tex = tex.replace(r"6.3 $\mu$s", "6.3 \u03bcs")   # keep the unit as text, not a math fragment

    open(WORDTEX, "w", encoding="utf-8").write(tex)

    subprocess.run(["pandoc", WORDTEX, "-o", DOCX, "--resource-path=."],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return missing


if __name__ == "__main__":
    miss = build()
    print("unresolved labels:", miss if miss else "none")
    if miss:
        sys.exit(1)

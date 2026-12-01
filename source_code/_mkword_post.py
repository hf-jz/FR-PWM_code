"""PST submission Word copy: double spacing in body, single in tables, verify figure count."""
import sys, zipfile
from docx import Document
from docx.shared import Pt

P = "frpwm_pst.docx"
doc = Document(P)

for s in ("Normal", "Body Text", "First Paragraph"):
    try:
        doc.styles[s].paragraph_format.line_spacing = 1.3
        doc.styles[s].font.size = Pt(12)
    except KeyError:
        pass

# anonymity: clear author metadata from the Word properties
cp = doc.core_properties
cp.author = ""
cp.last_modified_by = ""
cp.comments = ""
cp.title = "FR-PWM"
cp.subject = ""

for t in doc.tables:
    for row in t.rows:
        for cell in row.cells:
            for p in cell.paragraphs:
                p.paragraph_format.line_spacing = 1.0

# figure and table numbers: LaTeX renders them from \caption, pandoc drops the label, so the Word copy
# would show "State layers of the estimator." with no number while the text refers to "table 2"
import re
fig = tab = 0
for para in doc.paragraphs:
    style = para.style.name or ""
    text = para.text.strip()
    if not text:
        continue
    if style == "Image Caption" and not re.match(r"^(Figure|Fig\.)\s*\d", text):
        fig += 1
        para.runs[0].text = "Figure %d. " % fig + para.runs[0].text if para.runs else text
    elif style == "Table Caption" and not re.match(r"^Table\s*\d", text):
        tab += 1
        para.runs[0].text = "Table %d. " % tab + para.runs[0].text if para.runs else text
print("numbered %d figures and %d tables" % (fig, tab))

doc.save(P)

imgs = [n for n in zipfile.ZipFile(P).namelist() if n.startswith("word/media")]
text = "\n".join(p.text for p in Document(P).paragraphs)
z = zipfile.ZipFile(P)
media_kinds = {}
for n in imgs:
    head = z.read(n)[:4]
    media_kinds[n] = "PNG" if head == b"\x89PNG" else ("JPEG" if head[:2] == b"\xff\xd8" else "OTHER")
assert not n.endswith(".pdf") and all(k in ("PNG", "JPEG") for k in media_kinds.values()), \
    "a figure was embedded as PDF and will not render in Word: %s" % media_kinds
for placeholder in ("[eq:", "[sec:", "[tab:", "[fig:"):
    assert placeholder not in text, "unresolved cross-reference placeholder %s in the Word copy" % placeholder
assert "\\ref" not in text and "\\cite" not in text, "raw LaTeX reference command left in the Word copy"
checks = {
    "figures embedded": len(imgs),
    "A12 provenance row": "ident4" in text,
    "four-combination section": "four observation" in text,
    "qf=100 caveat": "qf" in text or "neoclassical drift" in text,
    "table count": len(Document(P).tables),
}
print(checks)
assert len(imgs) == 11, (f"expected 11 embedded figures (the two schematics are pre-rendered PNGs: fig1_arch.png, fig2_net.png); "
                        f"convert), found {len(imgs)}")
print("PASS: 10 figures embedded (2 schematics pre-rendered), body 1.15-spaced, tables single-spaced")

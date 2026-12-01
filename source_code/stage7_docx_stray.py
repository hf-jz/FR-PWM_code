"""Locate the stray numeral and list the citation markers actually present in the Word copy."""
import re
from docx import Document

text = "\n".join(p.text for p in Document("frpwm_pst.docx").paragraphs)
for m in re.finditer(r"(?<![\d.])99(?![\d.])", text):
    print("stray 99 context:", repr(text[max(0, m.start() - 90):m.start() + 40]))
nums = sorted({int(n) for grp in re.findall(r"\[(\d+(?:,\s*\d+)*)\]", text) for n in grp.split(",")})
print("citation numbers present:", nums)
print("count:", len(nums))

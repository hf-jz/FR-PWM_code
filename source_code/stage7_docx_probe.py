"""Inspect a .docx: media types, unresolved placeholders, math-object and drawing counts, metadata."""
import re
import sys
import zipfile

path = sys.argv[1] if len(sys.argv) > 1 else "frpwm_pst.docx"
z = zipfile.ZipFile(path)
names = [n for n in z.namelist() if n.startswith("word/media/")]
print("media files: %d" % len(names))
for n in names[:14]:
    head = z.read(n)[:8]
    kind = "PDF" if head.startswith(b"%PDF") else ("PNG" if head.startswith(b"\x89PNG") else
            ("JPEG" if head.startswith(b"\xff\xd8") else repr(head)))
    print("  %-24s %-8s %8d bytes" % (n.split("/")[-1], kind, len(z.read(n))))

doc = z.read("word/document.xml").decode("utf-8", "replace")
txt = re.sub(r"<[^>]+>", "", doc)
for pat in ("[eq:", "[sec:", "[tab:", "[fig:", "\\ref", "\\cite", "[@", "../NULL"):
    print("occurrences %-8s %d" % (pat, txt.count(pat)))
print("math objects: %d" % doc.count("<m:oMath"))
print("drawings: %d" % doc.count("<w:drawing"))
rels = z.read("word/_rels/document.xml.rels").decode("utf-8", "replace")
bad = [m for m in re.findall(r'Target="([^"]+)"', rels) if m.startswith("../")]
print("external/broken rel targets: %d %s" % (len(bad), bad[:5]))
core = z.read("docProps/core.xml").decode("utf-8", "replace")
for tag in ("dc:creator", "cp:lastModifiedBy", "dc:title"):
    m = re.search(r"<%s>(.*?)</%s>" % (tag, tag), core)
    print("%-18s %r" % (tag, m.group(1) if m else None))

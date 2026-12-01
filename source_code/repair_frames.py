"""Repair campaign_frames.csv: the writer joined fields with commas while the decision/regime fields
themselves contain commas, so the file was unparseable. Split on top-level commas only, then re-quote."""
import csv
import io

SRC = "stage12/campaign_frames.csv"
COLS = ["shot", "t", "Q", "ood", "decision", "allowed", "degrade", "regime", "latency_ms"]


def split_top(line):
    out, depth, cur, quote = [], 0, [], False
    for ch in line.rstrip("\n"):
        if ch == "'" and depth > 0:
            quote = not quote
        if ch in "{([":
            depth += 1
        elif ch in "})]":
            depth -= 1
        if ch == "," and depth == 0 and not quote:
            out.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    out.append("".join(cur))
    return out


def main():
    lines = [l for l in io.open(SRC, encoding="utf-8").read().splitlines() if l.strip()]
    header = split_top(lines[0])
    assert header == COLS, header
    rows, bad = [], 0
    for l in lines[1:]:
        f = split_top(l)
        if len(f) != len(COLS):
            bad += 1
            continue
        rows.append(dict(zip(COLS, f)))
    assert bad == 0, "%d lines with the wrong field count" % bad
    assert all(r["allowed"] in ("True", "False") for r in rows), "allowed is not boolean"
    assert len({r["shot"] for r in rows}) == 10, "expected ten discharges"
    with io.open(SRC, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    print("repaired %d rows, %d columns, %d discharges" % (len(rows), len(COLS), len({r["shot"] for r in rows})))


if __name__ == "__main__":
    main()

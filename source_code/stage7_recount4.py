"""Three-way supervisor status counted from the per-frame log on the Table-5 basis (39 frames per shot)."""
import ast
import csv
import statistics

rows = [r for r in csv.DictReader(open("stage5/data/mast_frame_logs.csv")) if int(r["frame_id"]) < 39]
counts = {}
per_shot = {}
for r in rows:
    try:
        st = ast.literal_eval(r["check_status"])["status"]
    except Exception:  # noqa: BLE001
        st = "unknown"
    counts[st] = counts.get(st, 0) + 1
    per_shot.setdefault(r["discharge_id"], []).append(st)

n = len(rows)
print("frames %d" % n)
for k, v in sorted(counts.items(), key=lambda kv: -kv[1]):
    print("  %-10s %5d  %.1f%%" % (k, v, 100 * v / n))

app = [sum(s == "approved" for s in v) / len(v) for v in per_shot.values()]
dec = [sum(s == "approved" for s in v) / max(sum(s != "unknown" for s in v), 1) for v in per_shot.values()]
print("median approved/all %.1f%% | median approved/decided %.1f%%"
      % (100 * statistics.median(app), 100 * statistics.median(dec)))

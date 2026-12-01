"""Per-discharge latency percentiles (the definition used in the paper) and the HIL log columns."""
import csv
import statistics

rows = list(csv.DictReader(open("stage5/data/mast_frame_logs.csv")))
by = {}
for r in rows:
    v = r["latency_ms"]
    try:
        by.setdefault(r["discharge_id"], []).append(float(v))
    except ValueError:
        pass


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(round(q * (len(v) - 1))))]


p95 = [pct(v, 0.95) for v in by.values()]
p50 = [pct(v, 0.5) for v in by.values()]
print("per-discharge p95: min %.1f max %.1f | p50: min %.1f max %.1f | shots %d"
      % (min(p95), max(p95), min(p50), max(p50), len(by)))

hl = list(csv.DictReader(open("stage5/data/hil_step_logs.csv")))
print("hil columns:", list(hl[0].keys()))
for k in hl[0]:
    if "lat" in k.lower() or "time" in k.lower() or "us" in k.lower():
        vals = [r[k] for r in hl[:5]]
        print("  ", k, vals)

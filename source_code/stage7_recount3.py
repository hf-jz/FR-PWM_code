"""OOD statistic restricted to the first 39 frames of each discharge (same basis as Table 5)."""
import csv

rows = [r for r in csv.DictReader(open("stage5/data/mast_frame_logs.csv")) if int(r["frame_id"]) < 39]
ood = [float(r["ood_score"]) for r in rows if r["ood_score"] not in ("", "nan")]
print("frames %d | OOD>0.5 %d (%.1f%%) | median %.3f | max %.2f"
      % (len(rows), sum(o > 0.5 for o in ood), 100*sum(o > 0.5 for o in ood)/len(ood),
         sorted(ood)[len(ood)//2], max(ood)))

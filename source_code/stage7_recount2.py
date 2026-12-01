"""Which archived replay artifact supports the paper's percentages? Compute both."""
import csv
import statistics

rows = list(csv.DictReader(open("stage5/data/figure5_replay.csv")))
n_frames = [int(r["approved"]) + int(r["rejected"]) + int(r["held"]) for r in rows]
tot = sum(n_frames)
ap = sum(int(r["approved"]) for r in rows)
rj = sum(int(r["rejected"]) for r in rows)
hd = sum(int(r["held"]) for r in rows)
print("figure5_replay.csv: shots %d, frames %d (per shot %s)" % (len(rows), tot, sorted(set(n_frames))))
print("  approved %.1f%% rejected %.1f%% held %.1f%%" % (100*ap/tot, 100*rj/tot, 100*hd/tot))
allf = [int(r["approved"]) / (int(r["approved"]) + int(r["rejected"]) + int(r["held"])) for r in rows]
decf = [int(r["approved"]) / max(int(r["approved"]) + int(r["rejected"]), 1) for r in rows]
print("  median approved/all %.1f%% | median approved/decided %.1f%%" % (100*statistics.median(allf), 100*statistics.median(decf)))
print("  median frames/shot %.0f" % statistics.median(n_frames))

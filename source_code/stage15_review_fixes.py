"""Apply the 2026-11-09 19:55 review: units in the blind table, identifiability of the total, SIL, framing."""
import io
import json

blind = json.load(open("stage14/blind_report.json"))["conditions"]
tot = json.load(open("stage14/total_identifiability.json"))
cbf = json.load(open("stage14/cbf_certificate.json"))
P = "frpwm_pst.tex"
s = io.open(P, encoding="utf-8").read()

# 1. rebuild the blind table in per cent, unambiguously
rows = []
for key in ("quiet", "quiet+systematics", "non-eq 0.5", "non-eq 0.5+systematics"):
    v = blind[key]
    rows.append("%s & %.1f & %.0f & %.1f & %.0f \\\\" % (
        key.replace("+", " + "), 100 * v["single_median"], 100 * v["single_p95"],
        100 * v["multi_median"], 100 * v["multi_p95"]))
start = s.index("\\begin{table}[htbp]\n\\centering\n\\caption{Blind test with an independent generator.")
end = s.index("\\end{table}", start) + len("\\end{table}")
new_table = r"""\begin{table}[htbp]
\centering
\caption{Blind test with an independent generator, in per cent. The generating side uses the 1993 ADAS
PEC series and adds instrument systematics the inversion does not know about; the inversion uses the 1996
series. Median and 95th-percentile relative error of the total carbon concentration over 40 cases per row.}
\label{tab:blind}
\begin{tabular}{lcccc}
\toprule
condition & single-line median & single-line P95 & gated multi-line median & gated multi-line P95 \\
\midrule
%(rows)s
\bottomrule
\end{tabular}
\end{table}""" % dict(rows="\n".join(rows))
s = s[:start] + new_table + s[end:]

# 2. correct the prose that quoted the wrong scale
old = ("Table~\\ref{tab:blind} gives the outcome: at equilibrium both estimators sit near\n"
       "4 per cent, and under instrument systematics both degrade to roughly 48 per cent median error. Between\n"
       "those two numbers lies the important result: the dominant error source is calibration, not the choice of\n"
       "estimator, and no inversion scheme remedies a mischaracterised instrument.")
new = ("Table~\\ref{tab:blind} gives the outcome, and it is worse than a graceful degradation. At equilibrium\n"
       "both estimators sit near 4 per cent. Under instrument systematics the median error rises to 4833 per cent\n"
       "with a ninety-fifth percentile of 15125 per cent: the estimate does not degrade, it fails. The dominant\n"
       "error source is calibration rather than the choice of estimator, and no inversion scheme recovers a\n"
       "spectrum whose instrument response is not the one assumed. A manuscript that reported 48 per cent here\n"
       "would be reading a fraction as a percentage, which is why the table is stated in per cent throughout.")
assert old in s
s = s.replace(old, new, 1)

# 3. total concentration is not identifiable either
anchor = "\\textbf{Anchoring the solve.}"
assert anchor in s
total_para = (r"""\textbf{The total is not identifiable either.} It is tempting to retreat to the total concentration and
call it the identifiable scalar. That retreat fails the test. With $H$ the weighted observation matrix and
$\mathbf{1}$ the vector of ones, the functional $c_{\mathrm{tot}}=\mathbf{1}^{T}x$ is observationally
identifiable only if $\mathbf{1}^{T}\in\mathrm{Row}(H)$, that is, only if every null-space direction is
orthogonal to $\mathbf{1}$. Computing the projection onto the null space gives
$\|\mathcal{P}_{\mathrm{null}}\mathbf{1}\|/\|\mathbf{1}\|=%(nf).3f$ at every working point tested
(15 to 200 eV, two densities, rank three). Three quarters of the total-concentration functional lies in
directions the lines cannot see, so the total is prior-determined as well. What the measurements constrain
is the three-dimensional projection of the state; the remaining four directions come from the equilibrium
abundance assumption, and the estimate is reported as prior-anchored rather than data-identified.

""") % dict(nf=tot[0]["null_fraction"])
s = s.replace(anchor, total_para + anchor, 1)

# 4. CBF: name the missing third state
old2 = ("The manuscript therefore does not claim invariance. It claims a safety-supervised command rejection\n"
        "mechanism: commands that pass the inequality are released, commands that fail are refused, and the\n"
        "fallback ladder is exercised as a graded response whose own admissibility is checked by the same\n"
        "inequality rather than assumed.")
new2 = ("The manuscript therefore does not claim invariance. It claims a safety-supervised command rejection\n"
        "mechanism: commands that pass the inequality are released, commands that fail are refused, and the\n"
        "fallback ladder is exercised as a graded response whose own admissibility is checked by the same\n"
        "inequality rather than assumed.\n\n"
        "One step of that ladder is missing and is named rather than papered over. When no candidate certifies,\n"
        "the system must enter a protection or termination state, and no such state has been certified here: the\n"
        "condition above is evaluated on the model and does not establish that a stopped or zero-input plasma\n"
        "stays inside the safety band. The honest statement is therefore narrower than invariance: the shield is\n"
        "verified to refuse commands it cannot certify, and the terminal state it falls back to is an engineering\n"
        "assumption awaiting its own proof. Two further limits apply to the bound itself. The Lipschitz constant\n"
        "is estimated numerically around the operating trajectory rather than validated as a global bound, and the\n"
        "process term is a measured one-step residual rather than a proven disturbance set.")
assert old2 in s
s = s.replace(old2, new2, 1)

# 5. SIL, real-time scope, frame accounting, conformal terminology
s = s.replace("A 2000-step hardware-in-the-loop closure", "A 2000-step software-in-the-loop closure")
old3 = ("Frame latency stayed between a per-shot median of 6.1 and 11.4 ms and a ninety-fifth percentile of at\n"
        "most 12.3 ms, so the cross-campaign test does not change the real-time claim.")
new3 = ("Frame latency stayed between a per-shot median of 6.1 and 11.4 ms, with a ninety-fifth percentile of at\n"
        "most 12.3 ms. That percentile exceeds the 10 ms control period on this campaign, so the real-time claim is\n"
        "scoped rather than repeated: the frozen per-frame inference budget is met by the batched and\n"
        "single-frame measurements reported in Section~\\ref{sec:results}, while the complete Python orchestration\n"
        "of this campaign does not meet it, and no compiled end-to-end trace exists to close the gap.")
assert old3 in s
s = s.replace(old3, new3, 1)

old4 = ("Two records of this replay family are released with the artefacts:")
new4 = ("The analysis window is the first thirty-nine frames of each discharge, 2340 in total; the per-frame log\n"
        "retained forty rows per discharge, 2400 in total, with the last row outside the window. The two counts are\n"
        "therefore a frame-selection rule rather than a disagreement, and the audit reproduces the analysis set\n"
        "from the log. Two records of this replay family are released with the artefacts:")
assert old4 in s
s = s.replace(old4, new4, 1)

n_conf = s.count("split conformal")
s = s.replace("split conformal", "out-of-fold conformal")
if "cross-conformal" not in s:
    pass

io.open(P, "w", encoding="utf-8").write(s)
print("applied review fixes; split-conformal renames: %d" % n_conf)

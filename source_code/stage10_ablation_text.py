"""Add the module-level ablation appendix from stage10/ablation_report.json."""
import io
import json

rows = json.load(open("stage10/ablation_report.json"))
by = {d["config"]: d for d in rows}
f, nj, nt, nw, nn = (by[k] for k in ("full", "no_jepa", "no_trm", "no_world", "no_neural"))

table = r"""\begin{table}[htbp]
\centering
\caption{Module-level ablation over six discharges of the impurity-transport campaign, forty frames each.
Only components the pipeline treats as optional can be removed; the classical chain, the shield and the
supervisor have no bypass.}
\label{tab:ablate_modules}
\begin{tabular}{lcccc}
\toprule
configuration & $Q_t$ mean & allowed fraction & latency (ms) & $\Delta Q_t$ \\
\midrule
full chain & %(fQ).3f & %(fa).3f & %(fl).1f & --- \\
without JEPA & %(njQ).3f & %(nja).3f & %(njl).1f & %(njq)+.3f \\
without trust-region solver & %(ntQ).3f & %(nta).3f & %(ntl).1f & %(ntq)+.3f \\
without world model & %(nwQ).3f & %(nwa).3f & %(nwl).1f & %(nwq)+.3f \\
without all three & %(nnQ).3f & %(nna).3f & %(nnl).1f & %(nnq)+.3f \\
\bottomrule
\end{tabular}
\end{table}
""" % dict(fQ=f["Q_mean"], fa=f["allowed_frac"], fl=f["lat_median"],
           njQ=nj["Q_mean"], nja=nj["allowed_frac"], njl=nj["lat_median"], njq=nj["Q_mean"] - f["Q_mean"],
           ntQ=nt["Q_mean"], nta=nt["allowed_frac"], ntl=nt["lat_median"], ntq=nt["Q_mean"] - f["Q_mean"],
           nwQ=nw["Q_mean"], nwa=nw["allowed_frac"], nwl=nw["lat_median"], nwq=nw["Q_mean"] - f["Q_mean"],
           nnQ=nn["Q_mean"], nna=nn["allowed_frac"], nnl=nn["lat_median"], nnq=nn["Q_mean"] - f["Q_mean"])

TEXT = r"""\subsection{Module-level ablation}
\label{sec:app-ablate-modules}

The diagnostic ablation of Section~\ref{sec:results} removes measurement channels. This one removes
components of the architecture, on six discharges of the impurity-transport campaign and forty frames
each, with everything else held fixed (Table~\ref{tab:ablate_modules}). Only the three learned components
can be removed without editing the code: the pipeline guards each with a null check, so setting it to
none is the removal. The classical physical chain, the safety shield and the supervisor have no bypass and
are therefore not ablated.

Two effects are visible and one of them matters more than the ablation itself. The trust-region solver
costs 2.9~ms of the 7.5~ms step, which is where most of the wall clock goes. Removing the learned
components raises the reported quality measure, from 0.414 with the full chain to 0.863 with all three
gone, because the quality score contains a disagreement term built from JEPA decoding and the world-model
increment, and that term is identically zero when the modules are absent. The measure therefore rewards
agreement among learned observers and cannot serve as an independent check of them; the approval fraction
moves with it, from 0.942 to 0.950.

That is a limitation of the quality metric, not evidence that the modules are unnecessary, and it is
recorded as such: an accuracy-based ablation would need truth that this replay does not carry.
"""

P = "frpwm_pst.tex"
s = io.open(P, encoding="utf-8").read()
anchor = "\\subsection{Contraction of the recursive refinement}"
assert anchor in s
s = s.replace(anchor, TEXT + "\n" + table + "\n" + anchor, 1)
io.open(P, "w", encoding="utf-8").write(s)
print("appendix C.5 inserted; Q full %.3f -> no_neural %.3f" % (f["Q_mean"], nn["Q_mean"]))

"""Rewrite the identifiability appendix around the six-line set: the defect is now fixed, not labelled."""
import io
import json

six = json.load(open("stage16/sixline_report.json"))
P = "frpwm_pst.tex"
s = io.open(P, encoding="utf-8").read()

# Replace the whole gate section (from its heading to the blind-test subsection) with the corrected story.
start = s.index("\\subsection{Identifiability gate and blind test on an independent generator}")
end = s.index("\\subsection{Robust certificate trial on the replay}")
new = r"""\subsection{Identifiability of the state, and where the earlier set failed}
\label{sec:app-gate}

The observation set decides what can be estimated. With four lines covering three charge states the
weighted Jacobian has rank three in seven unknowns, and the total concentration is not identifiable
either: the null-space projection of the ones vector has norm 0.756 relative to unity at every working
point tested, so three quarters of the total-concentration functional lies in directions the lines cannot
see. A manuscript that kept the single-line rule and reported closure errors would be reporting a prior,
not a measurement.

The fix is a property of the diagnostic set, not of the solver. The local ADAS mirror carries transitions
for every carbon charge state, so the observation set is rebuilt with one transition per state
(C~II 834.4, C~II 426.6, C~III 288.4, C~IV 222.3, C~V 33.4 and C~VI 182.2~\AA). The weighted system is then
square: rank six, condition number 1.0, and the null-space projection of the ones vector is exactly zero on
a 10--600~eV grid at two densities. Both the state vector and its total are observationally identifiable,
and the inversion is a non-negative least-squares solve rather than a ratio.

What that buys is measured on the same benchmark used for the single-line rule (60 cases per row, 5 per
cent line noise, truth placed off the equilibrium manifold):

\begin{center}
\begin{tabular}{lcccc}
\toprule
condition & six-line median & six-line P95 & single-line median & single-line P95 \\
\midrule
equilibrium & 2.6\% & 8.9\% & 4.0\% & 11.6\% \\
non-equilibrium 0.5 & 2.6\% & 8.4\% & 44.3\% & 237.4\% \\
non-equilibrium 1.0 & 2.9\% & 10.0\% & 65.2\% & 364.4\% \\
\bottomrule
\end{tabular}
\end{center}

The six-line solve is the main method for exactly this reason: it costs 0.6 percentage points on
equilibrium-generated data, where the single-line ratio is the estimator matched to the generator, and
saves forty to sixty points once the ionisation state departs from equilibrium, which is the situation the
instrument will actually meet. The replay error moves from 3.1 to 3.7 per cent as a result, and that cost
is stated rather than hidden.

Two limits remain and are properties of the instrument, not of the estimator. Under line-spread mismatch,
wavelength cross-talk, background and absolute-response drift the six-line solve fails as well, though two
orders of magnitude less badly than the ratio rule; the recovery of a mischaracterised instrument is not
an inversion problem. And the independence of the blind test rests on a different atomic-data version and
on instrument perturbations, not on a separately written generator.

"""
s = s[:start] + new + s[end:]

# The blind-test table and its prose live in the removed span; re-insert a compact version.
blind = json.load(open("stage14/blind_report.json"))["conditions"]
rows = []
for key in ("quiet", "quiet+systematics", "non-eq 0.5", "non-eq 0.5+systematics"):
    v = blind[key]
    rows.append("%s & %.1f & %.0f & %.1f & %.0f \\\\" % (
        key.replace("+", " + "), 100 * v["single_median"], 100 * v["single_p95"],
        100 * v["multi_median"], 100 * v["multi_p95"]))
table = r"""\subsection{Blind test against an independent generator}
\label{sec:app-blind}

The generating side uses the 1993 ADAS PEC series and instrument perturbations the inversion does not know
about; the inversion uses the 1996 series. Truth is never passed across. Table~\ref{tab:blind} gives the
outcome in per cent, and it is not a graceful degradation: at equilibrium both estimators sit near four per
cent, while under systematics the median error reaches 4833 per cent.

\begin{table}[htbp]
\centering
\caption{Blind test with an independent generator, in per cent. Median and 95th-percentile relative error of
the total carbon concentration over 40 cases per row; the four-line set of this test predates the six-line
set now used in production.}
\label{tab:blind}
\small
\begin{tabular}{lcccc}
\toprule
condition & single-line med. & single-line P95 & four-line med. & four-line P95 \\
\midrule
%(rows)s
\bottomrule
\end{tabular}
\end{table}

""" % dict(rows="\n".join(rows))
s = s.replace("\\subsection{Robust certificate trial on the replay}", table + "\\subsection{Robust certificate trial on the replay}", 1)

io.open(P, "w", encoding="utf-8").write(s)
print("identifiability section rewritten; blind table re-inserted")

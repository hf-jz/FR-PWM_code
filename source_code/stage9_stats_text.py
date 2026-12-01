"""Add the unit-level statistics section and the body pointer."""
import io

P = "frpwm_pst.tex"
s = io.open(P, encoding="utf-8").read()

APP = r"""\subsection{Statistics with the discharge as the unit}
\label{sec:app-stats}

Frames inside a discharge are strongly correlated, so treating the 2340 replay frames as independent
replicates would overstate the precision of every interval in this paper. Three statistics are therefore
formed per discharge and resampled over discharges, with ten thousand bootstrap replicates and a fixed
seed.

Coverage of the nominal ninety per cent conformal interval is 0.906 over 256 units, with a
discharge-level bootstrap interval of $[0.867, 0.941]$ and a Wilson interval of $[0.864, 0.936]$. Per-unit
coverage spans the whole range from 0 to 1, so the marginal figure is not carried by a few easy units.

The shift between the two campaigns is quantified the same way. The mean approved fraction is 0.800 over
the sixty discharges of the development campaign and 0.553 over the ten discharges of the
impurity-transport campaign, a difference of 0.247 with a bootstrap interval of $[0.059, 0.418]$, a
Mann--Whitney $p$ of 0.032 and a Cliff delta of 0.425. The effect is present and of moderate size on ten
units; it is not a statement about individual frames.

One comparison cannot be reconstructed from the archived records. The three-path table stores an
aggregate error per task rather than per sample and carries no truth column, so a paired signed-rank test
between the spectral, physical and fused paths is not available; that test needs per-sample predictions
and is listed as a gap rather than approximated from aggregate medians.

"""

anchor = "\\subsection{Contraction of the recursive refinement}"
assert anchor in s
s = s.replace(anchor, APP + anchor, 1)

BODY_OLD = "Of the 900 functional checks, fifteen per discharge, 899 are satisfied."
assert BODY_OLD in s
s = s.replace(BODY_OLD, BODY_OLD + " Because frames within a discharge are correlated, every interval "
              "quoted below is formed with the discharge as the unit and resampled over discharges "
              "(Appendix~\\ref{sec:app-stats}).", 1)

io.open(P, "w", encoding="utf-8").write(s)
print("inserted section and body pointer")

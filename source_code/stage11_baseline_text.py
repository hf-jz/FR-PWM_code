"""Insert the estimator benchmark (Appendix C.6) and a body sentence about the single-line rule."""
import io
import json

rep = json.load(open("stage11/baseline_report.json"))
S = rep["summary"]

rows = []
for sig in ("0.0", "0.2", "0.5", "1.0"):
    e = S[sig]
    rows.append("%s & %.3f & %.3f & %.3f & %.3f \\\\" % (
        sig, e["ratio"]["median"], e["tikhonov"]["median"], e["nnls"]["median"], e["enkf"]["median"]))
table = r"""\begin{table}[htbp]
\centering
\caption{Median relative error of the inferred total carbon concentration on a shared operator, forty
frames per case and five per cent line noise, as the ionisation state departs from equilibrium. The
column heading is the log-normal spread applied to the charge-state abundances before the spectra are
synthesised, so $0.0$ is equilibrium and $1.0$ is a factor of roughly three between neighbouring states.}
\label{tab:baseline}
\begin{tabular}{lcccc}
\toprule
departure $\sigma$ & single-line ratio & ridge least squares & non-negative least squares & Bayesian analysis \\
\midrule
%(rows)s
\bottomrule
\end{tabular}
\end{table}
""" % dict(rows="\n".join(rows))

TEXT = r"""\subsection{Estimator benchmark on a shared operator}
\label{sec:app-baseline}

The archived library supports only a one-parameter inversion, in which every regularised estimator
collapses to the same fit, so a comparison on it would be decoration. This section instead builds a
benchmark in which the inverse problem is genuinely ill posed: three carbon lines observe seven charge
states of a uniform chord, the design matrix has rank three, and the truth is deliberately placed off the
equilibrium abundance pattern that every estimator assumes. Four estimators see the same spectra, the
same operator and the same truth. The first is the rule the pipeline currently uses, a single line scaled
against a reference computed with the same forward operator; the others are ridge-regularised least
squares, non-negative least squares, and a linearised Bayesian analysis with an equilibrium prior.

Table~\ref{tab:baseline} reports the median error over 32 cases per row. At equilibrium the four agree,
between 3 and 4 per cent, which is the noise floor. As the abundance pattern departs from equilibrium the
single-line rule degrades monotonically to 61 per cent at $\sigma=1$, while the multi-line estimators stay
between 3 and 5 per cent. At the largest departure the paired difference against the ratio rule is
$-0.594$ with a bootstrap interval of $[-0.727, -0.404]$ and a Wilcoxon $p$ of $4.7\times10^{-10}$: the
single-line rule fails by construction when the charge-state distribution is not the one its reference
assumes, and fitting several lines at once is what removes the failure.

This is the one place in the paper where a baseline comparison identifies a defect in the architecture
rather than confirming it. The pipeline's inversion uses one line and an equilibrium reference; that is
adequate while ionisation stays close to equilibrium, and it is the first thing to change when the method
is taken to a regime where it does not. The multi-line solve is implemented in
\texttt{stage11\_baseline\_bench.py} and is not yet part of the frozen chain, so the reported closure
numbers still come from the single-line rule.
"""

P = "frpwm_pst.tex"
s = io.open(P, encoding="utf-8").read()
anchor = "\\subsection{Contraction of the recursive refinement}"
assert anchor in s
s = s.replace(anchor, TEXT + "\n" + table + "\n" + anchor, 1)

BODY = ("The inversion inside the chain uses a single line against an equilibrium reference. "
        "Appendix~\\ref{sec:app-baseline} shows what that costs: the rule is within 4 per cent of truth "
        "while ionisation stays near equilibrium and degrades to 61 per cent once the charge-state "
        "distribution departs from it, where a multi-line regularised solve stays near 4 per cent.")
needle = "Three limitations bound the claims."
assert needle in s
s = s.replace(needle, BODY + " " + needle, 1)

io.open(P, "w", encoding="utf-8").write(s)
print("inserted C.6 and body note")

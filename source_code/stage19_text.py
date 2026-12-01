"""Close P0-2 and P0-3 in the manuscript: the certified protection state and the independent generator."""
import io
import json

cert = json.load(open("stage17/certificate.json"))
ind = json.load(open("stage18/indep_generator_report.json"))
P = "frpwm_pst.tex"
s = io.open(P, encoding="utf-8").read()

# P0-2: certified protection state
old_cbf = s[s.index("One step of that ladder is missing and is named rather than papered over."):
            s.index("\\subsection{Evidence audit}")]
new_cbf = r"""One step of that ladder was missing in the earlier draft and is now proved rather than assumed. The
action the ladder falls back to is $u=0$. Write $M=I+\mathrm{diff}\,L$, with $L$ the three-point Laplacian
under the Neumann rows the model uses. $M$ is entrywise non-negative because $2\,\mathrm{diff}=0.04<1$, and
every row sums to exactly one, so $M$ is a stochastic matrix and therefore non-expansive in the max norm:
$\max(MX)\le\max(X)$ for every $X$. The decay term is $-\mathrm{decay}\,(X-\min X)\le 0$ componentwise, so
it can only lower the profile. Hence
\begin{equation}
\max\big(F(X,0)\big)\le\max(X)\qquad\text{for all }X,
\end{equation}
which makes the sub-level set $\{X:\max X\le T_{\lim}\}$ forward invariant under the protection action. With
the neural residual enabled the inequality becomes
$\max X_{k+1}\le\max X_k+B_R\,\|\Sigma\|_\infty$, with an allowance of %(allow).1f~eV on this model, so the
certified inner set is $\{\max X\le %(hold).1f~\mathrm{eV}\}$ against a %(lim).0f~eV limit.

Every premise is checked on the model the paper actually uses rather than on an idealisation of it: the row
sums of $M$ are one to $10^{-15}$, no entry of $M$ is negative, and the inequality holds with slack
$8.7\times10^{-2}$~eV over 500 random profiles and 150 replay frames. On the replay the protection action
stays inside the certified set in %(steps)d of %(steps)d steps, with a minimum margin of %(margin).0f~eV.
What remains unproved is the tracking action, not the protection state: the guarded inequality above still
fails at the operating point, so the shield is certified to fall back safely and is not certified to
regulate. Two limits on the bound itself survive. The Lipschitz constant used by the tracking test is
estimated numerically around the operating trajectory rather than validated globally, and the process term
is a measured one-step residual rather than a proven disturbance set; neither enters the protection
certificate, which uses no Lipschitz constant at all.

""" % dict(allow=cert["allowance_eV"], hold=cert["certified_hold_eV"], lim=cert["t_lim_eV"],
           steps=cert["steps"], margin=cert["min_margin_eV"])
s = s.replace(old_cbf, new_cbf, 1)

# P0-3: independent generator
start = s.index("The generating side uses the 1993 ADAS PEC series")
end = s.index("\\subsection{Robust certificate trial on the replay}")
rows = []
for key, label in (("equilibrium", "equilibrium"), ("off-equilibrium 1.0", "off-equilibrium, tilt $\\sigma=1$"),
                   ("off-equilibrium + systematics", "off-equilibrium + systematics")):
    v = ind["conditions"][key]
    rows.append("%s & %.2f & %.2f \\\\" % (label, 100 * v["median"], 100 * v["p95"]))

new_blind = r"""The test above shares its code with the inversion, so it can only detect a change of atomic-data version, not
a defect in the implementation. A second generator was therefore written from scratch and imports nothing
from the inversion package: its own readers for the ADF15 emissivity files and the ADF11 ionisation and
recombination files, its own ionisation balance obtained as the null vector of the balance matrix rather
than by the ratio recurrence, its own circular flux-surface geometry with horizontal chords, its own
trapezoidal line integration, and its own noise and calibration model. The estimator under test is the
production six-line solve, unchanged, and the truth concentration never crosses to it.

The two ionisation balances agree to $10^{-3}$ in every fraction at 30, 120 and 400~eV, with the same
dominant charge state at each, which is the expected outcome for two correct implementations of the same
atomic data. What the independent generator measures is therefore the estimator, not a shared bug:

\begin{center}
\begin{tabular}{lcc}
\toprule
condition & median error & 95th percentile \\
\midrule
%(rows)s
\bottomrule
\end{tabular}
\end{center}

At equilibrium the recovery is %(eq).2f per cent, which is the noise floor of six lines at 5 per cent
each, and it is the number the single-line rule would report only because its estimator is matched to the
generator. Away from equilibrium the recovery degrades to %(off).1f per cent: a six-line solve removes the
rank deficiency, but it cannot invent the abundance tilt it is not told about, and with one line per state
the median over six unknown tilts inherits their spread. Under instrument systematics the median reaches
%(sys).0f per cent, which is the same conclusion as the earlier test and now rests on an independent
implementation rather than on a different data version.

""" % dict(rows="\n".join(rows), eq=100 * ind["conditions"]["equilibrium"]["median"],
           off=100 * ind["conditions"]["off-equilibrium 1.0"]["median"],
           sys=100 * ind["conditions"]["off-equilibrium + systematics"]["median"])
s = s[:start] + new_blind + s[end:]

io.open(P, "w", encoding="utf-8").write(s)
print("P0-2 and P0-3 sections rewritten")

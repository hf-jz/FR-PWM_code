"""Apply the 2026-11-11 review: remove the contradictions, state the failures, cut the abstract.

Every change here is a deletion or a narrowing. No new experiment, no new number.
"""
import io
import re

P = "frpwm_pst.tex"
s = io.open(P, encoding="utf-8").read()


def swap(old, new, why):
    global s
    assert old in s, "anchor missing: " + why
    s = s.replace(old, new, 1)
    print("  ok  %s" % why)


# 1. abstract, 323 -> under 300 words
a0 = s.index("\\noindent\\textbf{Abstract}")
a1 = s.index("\\noindent\\textbf{Keywords:}")
abstract = r"""\noindent
Data-driven models for tokamak control are constrained in application less by prediction error than by four
properties that accuracy does not capture: consistency with the transport and atomic physics that generate the
measurements, identifiability of the inferred quantities, calibrated uncertainty, and a defined response
outside the training domain. This paper reports FR-PWM, a chain that carries these properties from observation
to actuator command. Line-integrated spectroscopy, magnetics, Thomson scattering and bremsstrahlung enter a
shared representation; a differentiable atomic layer turns line intensities into charge-state densities through
a six-transition inversion, one transition per ionisation stage; an ensemble Kalman estimator propagates charge
states at millisecond rates and transport states over hundreds of milliseconds; the dynamics are a physics core
plus a clipped learned residual; and a safety filter releases a command only when its certificate is satisfied.
On a synthetic library cross-checked against STRAHL, closure errors lie between 1.97 and 9.55 per cent and the
ninety per cent interval attains an empirical out-of-fold coverage of 0.906. Inference takes 0.95 ms per frame
in batches of eight and 3.02 ms for an isolated frame. Evidence is reported by class rather than pooled: closure
and identifiability are measured against known truth, a sixty-discharge MAST replay exercises the data path,
quality logic, safety decisions and timing with synthetic spectroscopic channels and satisfies 899 of 900
functional checks, and ten further discharges supply a pixel-space line-shape check on real charge-exchange
spectra. In a 120-frame robust-certificate trial no tracking command was certified, while one specified
protection action was proved forward-invariant and held for 200 steps. Real absolute spectroscopic inversion and
device closed-loop control are not demonstrated, and that boundary is stated where the results appear.

"""
abstract_words = len(abstract.split())
assert abstract_words < 300, abstract_words
s = s[:a0] + abstract + s[a1:]
print("  ok  abstract rewritten, %d words" % abstract_words)

# 2. conclusion: pass / partial / fail
c0 = s.index("This paper has described FR-PWM, a frozen chain")
c1 = s.index("\n", s.index("to plasmas that the library does not contain."))
concl = r"""This paper has described FR-PWM, a chain from line-integrated spectroscopy to actuator commands in which every
learned element is paired with a physical operator, every inferred quantity is graded for identifiability before
training, every interval is calibrated on held-out data, and only commands that satisfy a deterministic
certificate are released. Measured against criteria fixed before the experiments the record is mixed, and it is
stated as such. Met: closure errors between 1.97 and 9.55 per cent on the synthetic library, an empirical
out-of-fold coverage of 0.906 at the ninety per cent level, transport recovery of 2.2 and 4.7 per cent between
grid nodes with a margin of 14.4 to the competing solution, a physical response to a 1.8-fold temperature
extrapolation, and a safety kernel at 6.3 microseconds. Partly met: 899 of 900 functional checks over sixty MAST
discharges, and eight of nine STRAHL comparison cases inside the 0.6 per cent band with the ninth at 1.5 per cent
against a one per cent criterion. Not met: end-to-end orchestration of the Python chain, which exceeds the 10 ms
control period in the second campaign, and robust certification of any tracking command, which failed in all 120
frames tested. One specified protection action is proved forward-invariant and held for 200 steps; that
certificate does not extend to the tracking action or to closed-loop regulation. No real absolute spectroscopic
inversion and no device closed-loop control is demonstrated. The next step is a pre-registered device campaign in
which the same criteria are applied to plasmas that the library does not contain."""
s = s[:c0] + concl + s[c1:]
print("  ok  conclusion rewritten with the failures listed")

# 3. ADAS cited as the JOREK paper
swap("computed from ADAS rate coefficients \\cite{Hoelzl2021}",
     "computed from ADAS rate coefficients \\cite{Summers2004}",
     "ADAS now cites the ADAS manual, JOREK keeps its own citation")

# 4. the first line of the six reads C I
swap("(C~II 834.4, C~II 426.6, C~III 288.4, C~IV 222.3, C~V 33.4 and C~VI 182.2~\\AA)",
     "(C~I 834.4, C~II 426.6, C~III 288.4, C~IV 222.3, C~V 33.4 and C~VI 182.2~\\AA, one transition per "
     "ADAS ionisation stage \\texttt{pju\\#c0}--\\texttt{pju\\#c5})",
     "the 834.4 A line is labelled C I, matching the ADAS stage it comes from")

# 5. data availability
swap("The synthetic library, the trained weights, the calibration tables and the versioned bundle that reproduce "
     "the figures are available from the corresponding author on reasonable request.",
     "The synthetic library, the trained weights, the calibration tables and the versioned bundle are shipped as "
     "supplementary data files with the submission; the MAST data are public at the archive cited above, and "
     "material that cannot be redistributed is identified as such in the package manifest.",
     "data availability names the delivery route instead of only a request")

# 6. the two Hans are two people
swap("Chen Y, Wang J, Li Y, Han M and Han M 2026",
     "Chen Y, Wang J, Li Y, Han Min and Han Mingkun 2026",
     "reference 11 lists two distinct authors with the same family name")

# 7. obsolete closing sentence in app-gate
swap("""an inversion problem. And the independence of the blind test rests on a different atomic-data version and
on instrument perturbations, not on a separately written generator.""",
     """an inversion problem. The independence of the blind test is the subject of the next subsection, where the
generator is a separate implementation rather than a separate data version.""",
     "app-gate no longer claims the blind test is only a data-version change")

# 8. blind table: the gate rejected everything
t0 = s.index("\\begin{table}[htbp]\n\\centering\n\\caption{Blind test with an independent generator, in per cent. "
             "The generating side uses the 1993 ADAS")
t1 = s.index("\\end{table}", t0) + len("\\end{table}")
table = r"""\begin{table}[htbp]
\centering
\caption{Gated four-line inversion on the 1993-versus-1996 atomic-data blind test, in per cent. Median and
95th-percentile relative error of the total carbon concentration over 40 cases per row. The gate rejected all
40 cases in every row, so each figure is the single-line fallback and the table measures the gate rather than
the multi-line solver.}
\label{tab:blind}
\small
\begin{tabular}{lcc}
\toprule
condition & median & 95th percentile \\
\midrule
quiet & 4.1 & 11 \\
quiet + systematics & 4833.4 & 15125 \\
non-eq 0.5 & 37.0 & 126 \\
non-eq 0.5 + systematics & 1636.1 & 11151 \\
\bottomrule
\end{tabular}
\end{table}

The two columns that this table carried in an earlier draft were identical in every row, and the artefact
explains why: the gate recorded a rejection rate of 1.000 on all 40 cases of every condition, because the
four-line observation set has an effective rank of one to three against seven unknowns, so the multi-line
branch never ran and the reported number is always the fallback. That is a result about the gate and about the
diagnostic set, not about the solver, and the columns are collapsed here rather than presented as agreement
between two methods. The six-line set of Section~\ref{sec:app-gate} removes the rank deficiency and is measured
separately."""
s = s[:t0] + table + s[t1:]
print("  ok  blind table collapsed and the gate rejection stated")

io.open(P, "w", encoding="utf-8").write(s)
print("written")

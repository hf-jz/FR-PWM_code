"""Free one page: move the JOREK coordinate check into the appendix and tighten the new related-work paragraph."""
import io
import re

P = "frpwm_pst.tex"
s = io.open(P, encoding="utf-8").read()

# 1. lift the JOREK paragraph out of Data availability
m = re.search(r"A cross-code check was attempted in the other direction\..*?evidence\.\n", s, re.S)
assert m, "JOREK paragraph not found"
para = m.group(0)
s = s.replace(para, "A coordinate check against the gyro-fluid code JOREK \\cite{Hoelzl2021,Hoelzl2024} is "
                    "reported in Appendix~\\ref{sec:app-jorek}.\n", 1)

# 2. re-home it in Appendix C
section = ("\\subsection{Coordinate check against an external equilibrium code}\n"
           "\\label{sec:app-jorek}\n\n" + para.lstrip() + "\n")
anchor = "\\subsection{Contraction of the recursive refinement}"
assert anchor in s
s = s.replace(anchor, section + anchor, 1)

# 3. tighten the related-work paragraph
long_para_start = "Work contemporary with this one sharpens that boundary in four directions."
i = s.index(long_para_start)
j = s.index("permitted command.\n", i) + len("permitted command.\n")
short = ("Work contemporary with this one sharpens that boundary in four directions. Surrogate models "
         "predict impurity-driven microinstability growth rates from a gyrokinetic database with a "
         "physics-regularised loss \\cite{Chen2026}, which concerns stability rather than inversion of "
         "measured emission; self-supervised encoders compress eighty-eight diagnostic signals into a "
         "shared embedding \\cite{Yang2026}, which concerns representation rather than identifiability or a "
         "calibrated error; learned spectral fitting with atomic-physics corrections runs on a real "
         "charge-exchange system \\cite{Haskey2026}, the closest work in instrumentation, but estimates a "
         "line-of-sight temperature and rotation rather than a multi-diagnostic impurity state; and a "
         "physics-informed surrogate has been deployed inside a live equilibrium control loop "
         "\\cite{Grandin2026}, a bar this replay does not clear. FR-PWM differs in what it treats as the hard "
         "part: the identifiability of the state and the auditable link from an estimate to a permitted "
         "command.\n")
s = s[:i] + short + s[j:]

io.open(P, "w", encoding="utf-8").write(s)
print("moved %d chars to appendix, tightened paragraph" % len(para))

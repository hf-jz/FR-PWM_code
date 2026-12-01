"""Add the four 2025-2026 related works, verified against their publishers."""
import io

P = "frpwm_pst.tex"
s = io.open(P, encoding="utf-8").read()

PARA = ("Work contemporary with this one sharpens that boundary in four directions. Surrogate models now "
        "predict impurity-driven microinstability growth rates from a gyrokinetic database with a "
        "physics-regularised loss \\cite{Chen2026}, which is a statement about linear stability rather than "
        "about inverting measured emission. Large self-supervised encoders compress eighty-eight diagnostic "
        "signals into a shared embedding and reconstruct missing channels \\cite{Yang2026}, which addresses "
        "representation rather than identifiability or a calibrated error. Learned spectral fitting with "
        "atomic-physics corrections now runs on a real charge-exchange system \\cite{Haskey2026}, the closest "
        "work in instrumentation, but it estimates a line-of-sight temperature and rotation rather than a "
        "multi-diagnostic impurity state. Physics-informed surrogates have been deployed inside a live "
        "equilibrium control loop \\cite{Grandin2026}, which sets a deployment bar that the replay in this "
        "paper does not clear. FR-PWM differs from each in what it treats as the hard part: not the surrogate, "
        "the embedding or the fit, but the identifiability of the state and the auditable link from an "
        "estimate to a permitted command.\n\n")

anchor = "\\section{Architecture and principle of FR-PWM}"
assert anchor in s
s = s.replace(anchor, PARA + anchor, 1)

BIB = ("\\bibitem{Chen2026}\n"
       "Chen Y, Wang J, Li Y, Han M and Han M 2026 \\textit{Plasma Sci. Technol.} \\textbf{28} 104005 "
       "doi:10.1088/2058-6272/aea82a\n\n"
       "\\bibitem{Yang2026}\n"
       "Yang Z, Yang Z, Tian W \\textit{et al} 2026 \\textit{Commun. Phys.} "
       "doi:10.1038/s42005-026-02626-3\n\n"
       "\\bibitem{Haskey2026}\n"
       "Haskey S R, Grierson B, Kim S K, Chrystal C and Angulo A 2026 \\textit{Rev. Sci. Instrum.} "
       "\\textbf{97} 103524 doi:10.1063/5.0350726\n\n"
       "\\bibitem{Grandin2026}\n"
       "Grandin M, Mele A, Galperti C \\textit{et al} 2026 Experimental validation of a fast "
       "control-oriented, physics-informed surrogate model for plasma equilibrium reconstruction in the "
       "TCV tokamak arXiv:2606.09487\n\n")
tail = "\\end{thebibliography}"
assert tail in s
s = s.replace(tail, BIB + tail, 1)

io.open(P, "w", encoding="utf-8").write(s)
print("added paragraph and 4 bibitems")

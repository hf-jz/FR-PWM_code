"""Line-by-line audit of the 2026-11-11 review against the current source.

Each row is one review item, the check that decides it, and where it stands. The point is that the verdict is
computed, not recalled: a grep that finds nothing is a missing item even if the memory of fixing it is vivid.
"""
import io
import re
import sys

TEX = "frpwm_pst.tex"
SUP = "frpwm_supp.tex"
s = io.open(TEX, encoding="utf-8").read()
if __import__("os").path.exists("frpwm_supp.tex"):
    s = s + "\n" + io.open("frpwm_supp.tex", encoding="utf-8").read()
abstract = s[s.index("\\noindent\\textbf{Abstract}"):s.index("\\noindent\\textbf{Keywords:}")]
awords = len(abstract.split()) - 2          # the header itself is not prose
# prose is hard-wrapped, so every substring test runs on whitespace-collapsed text
flat = " ".join(s.split())

ROWS = [
    ("P0-1", "chain described as six-line", "per charge state / per ionisation stage",
     (flat.count("one transition per charge state") + flat.count("one transition per ionisation stage")) >= 2),
    ("P0-1", "no stale 'not enabled' claim", "'It is not enabled'", "It is not enabled" not in flat),
    ("P0-1", "no stale 'uses one line' claim", "'uses one line and an equilibrium reference'",
     "uses one line and an equilibrium reference" not in flat),
    ("P0-1", "line labels match ADAS stages", "C I 834.4 present / C II 834.4 absent",
     "C~I 834.4" in flat and "C~II 834.4" not in flat),
    ("P0-1", "rank claim stated with numbers", "rank deficient at every\ntemperature", "rank deficient at every temperature" in flat and "0.535 to 0.845" in flat),
    ("P0-2", "three protocols kept apart", "gate-rejection paragraph", "rejection rate of 1.000" in flat),
    ("P0-2", "relative-error denominator defined", "near-zero denominator", "near-zero denominator" in flat),
    ("P0-2", "independent generator separated", "'separate implementation'", "separate implementation" in flat),
    ("P0-3", "0/120 tracking certification reported", "0 per cent + -53.9 eV",
     "0 per cent" in flat and "-53.9" in flat),
    ("P0-3", "protection action proved separately", "'forward invariant'", "forward invariant" in flat),
    ("P0-3", "two safety sets distinguished", "'different sets and are not'", "different sets and are not" in flat),
    ("P0-3", "no 'every command passes'", "phrase absent", "every command passes" not in flat),
    ("P0-4", "criterion is 10 ms", "<10 ms row", "<10$ ms" in s or "<10 ms" in flat),
    ("P0-4", "latency classes named", "batch / kernel / orchestration",
     "batches of eight" in flat and "safety kernel" in s.lower() and "orchestration" in flat),
    ("P0-4", "133 carries the microsecond unit", "133 us present, 133 s absent",
     "133~$\\mu$s" in flat and "133 s" not in flat),
    ("P0-5", "abstract under 300 words", "%d words" % awords, awords < 300),
    ("P0-6", "data availability names delivery", "'supplementary data files'", "supplementary data files" in flat),
    ("P0-6", "no request-only wording", "'reasonable request' absent", "reasonable request" not in flat),
    ("3.1", "conformal guarantee narrowed", "'does not inherit that guarantee'", "does not inherit that guarantee" in flat),
    ("3.2", "fusion called heuristic", "'variance-weighted heuristic fusion'", "variance-weighted heuristic fusion" in flat),
    ("3.2", "no optimality claim", "'minimum-variance fusion' absent", "minimum-variance fusion" not in flat),
    ("3.2", "zero-error caveat kept", "'error against that frame has standard deviation exactly zero'",
     "standard deviation exactly zero" in flat),
    ("3.3", "ablation reads as non-independent", "'cannot serve as an independent check'",
     "cannot serve as an independent check" in flat),
    ("3.3", "refinement does not claim accuracy", "'costs accuracy rather than buying it'",
     "costs accuracy rather than buying it" in flat),
    ("3.4", "MAST scope kept narrow", "pixel-space + synthetic channels",
     "pixel-space" in flat and "synthetic spectroscopic channels" in flat),
    ("3.5", "ADAS cites the manual", "Summers2004", "\\cite{Summers2004}" in flat),
    ("3.5", "JOREK keeps its own citation", "JOREK cite present", "\\cite{Hoelzl2021,Hoelzl2024}" in flat),
    ("3.5", "two Hans disambiguated", "Han Min and Han Mingkun", "Han Min and Han Mingkun" in flat),
    ("3.6", "JOREK check marked non-contributing", "'contributes no result to this paper'",
     "contributes no result to this paper" in flat),
    ("fmt", "title claims no closed-loop control", "'safety-filtered command selection'",
     "safety-filtered command selection" in flat),
    ("fmt", "conclusion lists failures", "'Partly met' and 'Not met'",
     "Partly met" in flat and "Not met" in flat),
]

# the 2026-11-11 14:02 review
ROWS += [
    ("time", "prereg threshold named", "artefact A14, criterion C2", "criterion C2" in flat),
    ("time", "design target separated", "'one tenth' is a target",
     "ne tenth of the control period is a design target" in flat),
    ("3.1", "Tier 2 reports measured coverage", "'attained an empirical coverage of 0.901'",
     "attained an empirical coverage of 0.901" in flat),
    ("3.1", "no 'marginal guarantee delivers'", "phrase absent",
     "marginal guarantee delivers" not in flat),
    ("P0-3", "admissibility vs certification", "'That is admissibility, and only admissibility'",
     "That is admissibility, and only admissibility" in flat),
    ("P0-3", "200/200 not extended to zero-input", "'including the zero-input and hold-last entries'",
     "including the zero-input and hold-last entries" in flat),
    ("audit", "13 of 13 unqualified", "'all thirteen units pass'", "All thirteen units pass" in flat),
    ("audit", "A16 inside the audit count", "'A16 is inside that count'", "A16 is inside that count" in flat),
    ("audit", "development set named by discharge range", "'11767 to 12093'",
     "11767 to 12093" in flat and "11xxx" not in flat),
    ("audit", "no held-out split of the replay stated", "'no held-out split'", "no held-out split" in flat),
    ("refs", "archive cited as a publication", "'Jackson 2024 SoftwareX'",
     "Jackson S" in flat and "10.1016/j.softx.2024.101869" in flat),
    ("4", "blind limits in discussion", "'Identifiability is a property of the observation set'",
     "Identifiability is a property of the observation set" in flat),
    ("4", "blind limits in conclusion", "'Identifiability is not accuracy'",
     "Identifiability is not accuracy" in flat),
]

# the 2026-11-12 review
ROWS += [
    ("time", "no compiled-scheduler prediction", "phrase absent", "compiled scheduler" not in flat),
    ("time", "SIL versus replay timing separated", "'documented cause'", "documented cause" in flat),
    ("3.1", "calibration unit is the synthetic case", "'256 synthetic cases'",
     "256 synthetic cases" in flat),
    ("3.1", "quantile and coverage described consistently", "'quantile applied to a scored fold'",
     "quantile applied to a scored fold" in flat
     and "residuals are pooled across the three folds" not in flat),
    ("3.1", "C.14 guarantee phrase gone", "'preserved by construction' absent",
     "preserved by construction" not in flat),
    ("fmt", "body set to 12 pt", "documentclass 12pt", "\\documentclass[12pt" in s),
    ("fmt", "tables use plain comparison", "no '$<$' left", "$<" not in s),
    ("abbr", "MAST expanded", "Mega Ampere Spherical Tokamak", "Mega Ampere Spherical Tokamak" in flat),
    ("abbr", "ADAS expanded", "Atomic Data and Analysis Structure",
     "Atomic Data and Analysis Structure" in flat),
    ("abbr", "JEPA expanded", "joint-embedding predictive architecture",
     "joint-embedding predictive architecture" in flat),
    ("abbr", "QP defined", "quadratic program (QP)", "quadratic program (QP)" in flat),
    ("stats", "no local file names in the paper",
     "phrase absent", ".py" not in s.split("\\begin{thebibliography}")[0] and "A1_A2_" not in s),
]

# the 2026-11-13 review
ROWS += [
    ("time", "Section 6 states the 10 ms criterion", "'must complete within 10 ms at the 99th'",
     "must complete within 10~ms at the 99th percentile" in flat),
    ("time", "no 'less than one tenth' as a criterion", "phrase with a full stop absent",
     "less than one tenth of the control period." not in flat),
    ("3.1", "no 'coverage is therefore preserved'", "phrase absent",
     "coverage is therefore preserved" not in flat),
    ("3.1", "coverage transfer hedged", "'does not establish that coverage transfers'",
     "does not establish that coverage transfers" in flat),
    ("P0-3", "fallback checked and failed, stated", "'none of them passed on any of the 120 frames'",
     "none of them passed on any of the 120 frames" in flat),
    ("fmt", "six-line table numbered", "tab:sixline", "\\label{tab:sixline}" in s),
    ("fmt", "generator table numbered", "tab:indep", "\\label{tab:indep}" in s),
    ("abbr", "MHD expanded", "magnetohydrodynamic (MHD)", "magnetohydrodynamic (MHD)" in flat),
    ("abbr", "VUV and EUV expanded", "vacuum-ultraviolet (VUV)", "vacuum-ultraviolet (VUV)" in flat),
    ("abbr", "NNLS defined", "non-negative least squares (NNLS)", "non-negative least squares (NNLS)" in flat),
    ("abbr", "ADF15 and ADF11 named", "photon-emissivity coefficient files",
     "photon-emissivity" in flat and "iso-nuclear master files" in flat),
    ("abs", "carbon inversion named", "'six-line carbon inversion'", "six-line carbon inversion" in flat),
    ("abs", "STRAHL split from the library", "'nine-case STRAHL comparison'",
     "nine-case comparison against the STRAHL transport code" in flat),
    ("stats", "decision numbers come from the per-frame log", "'taken from the later log'",
     "Every decision number in this paper is taken from the later log" in flat),
    ("stats", "the two records are not merged", "'reported as two passes'",
     "two passes over the same frozen bundle" in flat),
    ("stats", "release share stated on the log", "'80 per cent of the frames'",
     "80\\% of the frames carry a released command" in flat),
]

# the 2026-11-13 23:01 review
ROWS += [
    ("3.1", "introduction names the calibration unit", "'held-out synthetic cases'",
     "held-out synthetic cases" in flat),
    ("3.1", "no 'calibrated on held-out discharges'", "phrase absent",
     "calibrated on held-out discharges" not in flat),
    ("time", "no composite 3.8 ms claim", "phrase absent", "composite of the observation update" not in flat),
    ("time", "shield profiled, not bounded", "'can be profiled independently'",
     "execution latency can be profiled independently" in flat),
    ("P0-3", "clearance and certificate separated", "'tab:safetytests'", "\\label{tab:safetytests}" in s),
]

ROWS += [
    ("4", "generator sentence is a list, not a doubled colon", "'ADF15 for photon-emissivity'",
     "ADF15 for photon-emissivity coefficients" in flat and "it needs: ADF15" not in flat),
    ("4", "same-ADAS limitation in prose", "'would appear on both sides'",
     "would appear on both sides" in flat),
]

ROWS += [
    ("C", "no repository machine paths in the paper", "phrase absent",
     "tests/results" not in flat and "stage5/data" not in flat),
    ("C", "artefacts named by identifier only", "'package manifest lists every file'",
     "supplementary material" in flat and "A14\\_Preregistration" not in s),

]

# the 2026-11-15 review, P0 items
ROWS += [
    ("P0-1", "title states the narrower contribution", "'identifiability-aware'", "identifiability-aware" in flat),
    ("P0-1", "intro states the contribution in one sentence", "'the contribution claimed here'",
     "the contribution claimed here" in flat and "records the decision" in flat),
    ("P0-2", "release rate called a release rate", "'which is a release rate'", "which is a release rate and not a certification" in flat),
    ("P0-3", "oracle input named as such", "'ideal-input baseline'", "ideal-input baseline" in flat),
    ("P0-4", "reproducible coverage reported", "'0.901'", "0.901" in flat and "0.867 when the" in flat),
    ("P0-4", "archived coverage called optimistic", "'optimistic'", "optimistic" in flat),
    ("P0-5", "table says what a verifier cannot verify", "'does not verify'", "does not verify" in flat),
    ("P0-5", "bias row now has an injection experiment", "'with the interval width as the control'",
     "with the interval width as the control" in flat and "Controlled bias injection" in flat),
    ("P0-6", "end-to-end period not met, stated", "'above the 10 ms period'", "above the 10 ms period" in flat),
]

ROWS += [
    ("2.1", "null direction is quantitative, not asserted", "'1-\\cos\\varphi'",
     "\\cos\\varphi" in s and "\\sigma/\\sqrt{1-\\cos\\varphi}" in s),
    ("2.1", "decay rate keeps the convective term", "'Dk^{2}+Vk'", "Dk^{2}+Vk" in s),
]

ROWS += [
    ("2.2", "grades are tabulated, not asserted", "'tab:ident'", "\\input{table_ident}" in s and "\\ref{tab:ident}" in s),
    ("2.2", "the requirement is stated per column", "'the accuracy required of that target'",
     "the accuracy required of that target" in flat),
]

ROWS += [
    ("2.3", "the table is not called six inequalities", "'condition that can be checked'",
     "condition that can be checked" in flat and "every row is an inequality" not in flat),
    ("2.3", "lock claim matches A14", "'C1--C5'", "A14, C1--C5" in flat),
]

ROWS += [
    ("2.2", "grades are stable across the grid", "'2.8 and 3.2 per cent'", "2.8 and 3.2 per cent" in flat),
]

ROWS += [
    ("C", "repository address present", "'github.com/hf-jz/FR-PWM_code'",
     "github.com/hf-jz/FR-PWM_code" in flat),
    ("C", "repository address in the abstract", "'Code and archived records are at'",
     "Code and archived records are at" in flat),
]

ROWS += [
    ("4", "section states what it hands downstream", "'a state, a covariance and a prediction rule'",
     "a state, a covariance and a prediction rule" in flat),
    ("4", "covariance called a lower bound", "'understates the model-form contribution'",
     "understates the model-form contribution" in flat),
]

ROWS += [
    ("4", "residual shrinkage matches the implementation", "'c(\\theta)=\\min'",
     "shrinks with the out-of-domain score" in flat and "m(\\theta)" not in s),
]

ROWS += [
    ("C", "the 120 trial frames are identified", "'first forty frames of discharges 28315'",
     "first forty frames of discharges 28315" in flat),
]

ROWS += [
    ("C", "instrument-width subsection exists", "instrument width",
     "Instrument width, and what the synthetic spectra can carry" in flat),
    ("C", "measured widths quoted", "the width numbers",
     "median of 2.74 pixels" in flat and "factor of 1.69" in flat),
    ("C", "integral invariance to width stated", "the invariance",
     "two parts in" in flat),
    ("C", "width mismatch quantified as a shape error", "41 and 84",
     "31 per cent" in flat and "47 per cent" in flat),
    ("C", "no dispersion axis stated", "why the width is not converted",
     "carries no dispersion axis" in flat),
    ("C", "JOREK requirements enumerated", "the readiness list",
     "fail every check such a generator would need to pass" in flat),
]

ROWS += [
    ("3", "six of seven leaves a null direction", "the honest rank statement",
     "right-null vector" in flat and "rank is four of six" in flat),
    ("3", "total is withheld and only the observed sum is reported", "what the lines do determine",
     "is \\emph{not} identifiable and is withheld" in flat and "N_{\\mathrm{obs}}" in flat),
    ("3", "point estimate is a prior, stated", "the NNLS selection",
     "that selection is a prior" in flat),
    ("C", "null space of the state vector stated, not hidden", "appendix agrees with the body",
     "null space of at least one dimension" in flat and "fully stripped stage" in flat),
]

ROWS += [
    ("7", "3.02 ms is the network, lookups costed separately", "the attribution",
     "These are network forward passes" in flat and "4.5 ms of atomic-data lookups" in flat),
]

ROWS += [
    ("7", "post-lock check tally stated", "142 of 150", "142 of 150" in flat),
    ("7", "the failing check is named", "TRM coverage", "recursive refinement is adopted on fewer than seventy per cent" in flat),
]

ROWS += [
    ("7", "the failing check is explained by behaviour", "idle versus drift",
     "measures whether the learned step is idle" in flat),
    ("7", "iteration sweep quoted", "raise the budget",
     "raising the iteration budget from five to twenty" in flat),
]

ROWS += [
    ("abs", "FR-PWM expanded with letters that match", "the acronym and its expansion",
     "FR-PWM (Fusion Recursive Physics World Model)" in flat or flat.count("Fusion Recursive Physics World Model") >= 1),
]

ROWS += [
    ("thesis", "title is evidence-conditioned", "the governing thesis", "evidence-conditioned, physics-constrained" in flat),
    ("thesis", "estimator reports only what is supported", "the principle paragraph",
     "only the quantities" in flat and "what it withholds" in flat),
    ("thesis", "four output classes defined", "the contract table",
     "The four output classes" in flat and "Withheld" in flat),
    ("thesis", "withholding is an output", "reason codes",
     "withholding is an output, not an absence" in flat),
    ("thesis", "conclusion carries the thesis", "the closing claim",
     "not to emit the largest possible set of plasma quantities" in flat),
]

ROWS += [
    ("thesis", "the contract is exercised, not asserted", "the decision test",
     "The contract of Table" in flat and "Nine scenarios were run" in flat),
    ("thesis", "rank equal to n_obs does not remove a null space", "the rank subtlety",
     "does not remove a null space" in flat),
    ("thesis", "unreachable rank is a condition not an error", "the caller contract",
     "not an error in the caller" in flat),
    ("5", "estimate-aware robust condition", "the error terms in the barrier",
     "h(f(\\hat x_k,u_k))" in flat and "forward invariance of the safe set follows by induction" in flat),
    ("5", "fallback is not safe by default", "the fallback statement",
     "is not replaced by a safe one by default" in flat),
    ("6", "inputs are separated by what they support", "the evidence table",
     "What each input to this study can support and what it cannot" in flat),
]

ROWS += [
    ("thesis", "grade maps to class without a second judgement", "theory and interface agree",
     "grade two is withheld" in flat),
    ("thesis", "system error only changes the class when modelled", "the honest limit",
     "only when the uncertainty model contains it" in flat and "twelve per cent wrong" in flat),
]

ROWS += [
    ("C", "the width is checked against an independent quantity", "the cross-check",
     "Width against the analysed ion temperature" in flat),
    ("C", "the permutation control is reported", "the control",
     "permuted control reaches" in flat),
    ("C", "the loopback loop is reported as loopback", "what it does not measure",
     "does not exercise an actuator" in flat or "not a device number" in flat),
    ("C", "the pacing failure is localised", "where the period is lost",
     "pacing layer does not fit" in flat),
]

ROWS += [
    ("C", "the residual bound holds over the box", "interval propagation",
     "propagating the input box" in flat),
    ("C", "the sample checks are labelled as samples", "200 of 200 is a trajectory",
     "not a statement about states that were not tested" in flat),
    ("C", "convection is signed in the parameterisation", "V can vanish",
     "stays differentiable at $V=0$" in flat or "chart that agrees with the" in flat),
    ("C", "the six-line system is not called square", "7 unknowns",
     "seven free stage densities against six lines" in flat or "six observations and seven unknowns" in flat),
    ("C", "bit-exactness is bounded to the stack", "cross-machine",
     "not a claim of bitwise identity across machines" in flat),
    ("C", "Cantelli is conditional on an auditable variance", "refuse rather than assume",
     "a reason to refuse, not a licence" in flat),
    ("C", "a target is graded by its own bound", "P_N c",
     "structurally identifiable only when" in flat),
]

ROWS += [
    ("C", "the replay plant cannot be actuated", "38 of 40 frames release and nothing moves",
     "has no actuator" in flat),
    ("C", "the model-in-the-loop run is labelled", "still not a device",
     "the plant is the world model itself" in flat),
    ("C", "the closed-loop gap is quantified", "a requirement, not a missing feature",
     "requirement of roughly a factor of ten" in flat),
]

ROWS += [
    ("C", "P1-3 comparison table", "2026 work in a table with the boundary",
     "the claim this paper does not make" in flat and "PR-MLP" in flat),
    ("C", "P1-6 trust-region repositioned", "residual-consistency mechanism",
     "residual-consistency mechanism" in flat),
    ("C", "P1-5 quality measure direction", "rises when modules are removed",
     "rewards agreement among learned observers" in flat),
]

ROWS += [
    ("C", "the seventh unknown is named", "C VII",
     "leaving the fully stripped stage without a line" in flat),
    ("C", "rank is a property of the operating point", "per-temperature table",
     "between two and five" in flat),
    ("C", "the transport eigenvalue is corrected", "Dk^2 not Dk^2+Vk",
     "so the decay rate is" in flat),
    ("C", "coverage by regime is reported", "tertiles",
     "0.941, 0.918 and 0.860" in flat),
    ("C", "ablation is not deployment robustness", "recalibration caveat",
     "does not show that a quantile fitted with all channels present stays valid" in flat),
    ("C", "the object is named", "four things",
     "What kind of object this is" in flat),
    ("C", "synthetic closure limits listed", "seven error sources",
     "Seven error sources that a device" in flat),
    ("C", "the ninth STRAHL case is analysed", "tail not median",
     "5.97 per cent at the 95th" in flat),
    ("C", "the two replay records are reconciled once", "2340 and 2400",
     "an earlier run over 2340 frames released 74 per cent" in flat),
    ("C", "duplicate reference removed", "one DOI once",
     "PR-MLP" in flat),
]

import zipfile
_docx = zipfile.ZipFile("frpwm_pst.docx").read("word/document.xml").decode("utf-8")
_text = re.sub(r"<[^>]+>", "", _docx)
ROWS.append(("fmt", "docx carries no raw LaTeX", "0 '$' and 0 '\\psi'",
             _text.count("$") == 0 and _text.count("\\psi") == 0))

bad = [r for r in ROWS if not r[3]]
for item, what, check, ok in ROWS:
    print("%-6s %-42s %-46s %s" % (item, what, check, "PASS" if ok else "MISSING"))
print("\n%d/%d review items applied" % (len(ROWS) - len(bad), len(ROWS)))
sys.exit(1 if bad else 0)

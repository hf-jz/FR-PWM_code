# Examples: one runnable file per formula family in the paper

Each file is self-contained: it implements the equation or algorithm as code, prints what it
computes, and asserts the number the paper prints. Running the directory is the check.

```bash
cd <repository root>
for f in examples/ex*.py; do /usr/bin/python3 "$f" || echo "FAILED: $f"; done
```

Requires `numpy`. Nothing else, and nothing outside this repository: every record read here ships
in `artefacts/`.

| file | what it implements | checked against |
|---|---|---|
| `ex01_zeff_forms.py` | equations (20) and (21): Z_eff from charge states, and from c_Z = n_Z/n_e with normalised fractions; the wrong normalisation (n_Z/n_D) shown to overstate Z_eff | identity to 1e-12 over 200 random compositions; the text's warning about the denominator |
| `ex02_identifiability.py` | equations (7) and (12): whitened Jacobian, right null space, target indicator Gamma_q | rank 6 of 7, Gamma(N_tot) = 1/sqrt(7) = 0.378, Gamma(N_obs) = 0; record A12: four observation sets all rank 2, conditioning 1088.5 -> 16.5 |
| `ex03_crlb.py` | equation (14): the target Cramer-Rao bound summed over the resolved directions, its projection onto the identifiable subspace, and why dropping a direction makes the number a lower bound | equality with c^T F^+ c to 1e-9; record A12: sigma_D 1.4-1.6 %, sigma_V 2.8-3.2 % |
| `ex04_conformal.py` | split conformal: the ceil((n+1)(1-alpha))-th score, the coverage it delivers, the repeated four-fold mean | record A1-A2: quantile 0.36223, coverage 0.90625, repeated mean 0.901 (the number in the abstract) |
| `ex05_robust_margin.py` | equation (55) and the three-term split of Delta; the gain, eps and L_f at which the certified set would admit the observed margin | record A23: Delta 283.357 eV, h_required 404.795 eV, gamma* 0.1838 (text: 283.4 eV, 404.8 eV, 0.184) |
| `ex06_residual_gate.py` | equations (34) and (35): B_R(o_t) = b_R max(0, 1-o_t) and kappa_t = min(1, B_R/||R||) | gate closes at o_t = 1, monotone in o_t; record A28: clip bound 11.4012 sigma, gated/ungated error at 1/5/20 steps |
| `ex07_strahl_cases.py` | the per-case median and 95th percentile of the STRAHL comparison, recomputed from the shipped rows | record A29: the eight verified cases (worst 0.55 %), and c9 reported rather than recomputed |
| `ex08_output_contract.py` | section 4's four output classes, driven through `library/frpwm/runtime/output_contract.py` | all four classes reached, including a withheld target whose operator and observation are exact |

## What these files are not

They are not the pipeline. `library/frpwm/` is the implementation, `source_code/` carries the
scripts that produced the records, and `tools/` carries the gates over them. The examples exist so
that a reader can execute a single equation in isolation, without assembling a diagnostic set, and
see the number the text claims.

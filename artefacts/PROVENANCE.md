# Which script produced which record

The records under `artefacts/` are the evidence. This file says where the code that wrote them lives.
Rows were filled by matching the record's file name to the script that reads or writes it; where no
script in this package mentions the file, the row says so rather than guessing.

## Recomputing from this package

`source_code/stage7_build_package.py` rebuilds `recomputed_summary.json` and the hashes from the files
in this tree, and `tools/check_manifest.py` verifies every shipped record against its SHA-256. Both run
here as they are.

The rest of `source_code/` and `tests/` was written against the development tree, where the modelling
library sat at `frpwm/` and its results at `frpwm/tests/results/`. This package keeps the library at
`library/frpwm` and the results at `artefacts/`, so those scripts need `FRPWM_ROOT` or an edited path
constant before they run. They are kept so the algorithm behind each number can be read and re-pointed.

## Produced by a script in this package

| record | producer |
|---|---|
| `A1_A2_Closure_Calibration` | `analysis/stage26_conformal_repro.py` |
| `A3_A4_Identifiability` | `tests/test_ident_4combos.py`, `source_code/stage14_p0_audit.py` |
| `A5_MAST_60Shot_Replay` | `tests/test_demo_mast.py` |
| `A7_Recursive_Refinement` | `tests/test_fullflow.py` |
| `A8_Diagnostic_Ablation` | `tests/test_diag_ablate.py`, `analysis/run_ablation.py` |
| `A9_A10_Timing` | `analysis/wcet_upsse.py`, `tests/test_hil.py` |
| `A12_Fisher_Observation_Sets` | `tests/test_ident_4combos.py` |
| `A13_Contraction` | `tests/test_core_contraction.py` |
| `A15_QP_Safety` | `tests/test_hil.py`, `analysis/stage50_loopback_hil.py`, `source_code/stage14_p0_cbf.py` |
| `A16_Spectral_Provenance` | `analysis/stage34_spectral_provenance.py` |
| `A17_Output_Contract` | `artefacts/A17_Output_Contract/output_contract.py` |
| `A18_Real_Data_Crosscheck` | `analysis/stage56_evidence_map.py` |
| `A19_Certified_Residual_Bound` | `analysis/stage53_certified_bound.py`, `source_code/stage17_certified_hold.py` |
| `A21_Identifiability_By_Stage` | `analysis/stage65_populated_functional.py`, `source_code/stage16_sixline.py` |
| `A22_SD_TIF` | `analysis/sdtif_run.py` |
| `A23_Barrier_Admissibility` | `analysis/p0_admissibility.py` |
| `A24_Independent_Audit` | `tools/audit_independent.py` |
| `A25_Certificate_Refusal` | `tools/certificate_refusal.py` |
| `A26_Reference_Audit` | `tools/reference_audit.py` |
| `A30_P0_Audit_Records` | `source_code/stage14_p0_audit.py`, `stage14_p0_blind.py`, `stage14_p0_cbf.py`, `stage14_total_ident.py`, `stage17_certified_hold.py`, `stage18_indep_gen.py`, `stage20_common_mode.py`, `analysis/stage27_bias_injection.py` |

## Records with no producer, but with a recompute

Six records came from the development tree without their producer script. `tools/recompute_records.py`
recomputes what the archived files themselves determine, and passes 19 checks:

| record | recomputed from the record |
|---|---|
| `A6_Uncertainty_Budget` | the five sources combine in quadrature on all 304 rows; stated coverage follows from the residuals; frame count matches |
| `A11_Rollout` | each of the four families rises from the first horizon to the twentieth; lengths match the stated horizons |
| `A14_Preregistration` | every criterion carries a numeric threshold, ids are unique, stages ascend |
| `A20_Closed_Loop` | released share follows from the counts; no cell releases more than its admissible count; the core stays inside the band |
| `A5_MAST_60Shot_Replay_postlock` | per-shot passes add up to the total; failing names match the rows; every shot ran the same number of checks |
| `A27_Real_Spectra_Search` | a conclusion, a method and a closing condition are stated |
| `A28_World_Ablation` | `source_code/stage71_world_ablation.py` |
| `A29_STRAHL_Cases` | `figures/make_strahl_table.py` (reads the record, writes the table) |

That is weaker than a producer: it cannot regenerate the data, only show that the record is internally
consistent and that the numbers the manuscript quotes are the ones in the file.

## Figures and tables

`figures/` holds one script per float, except Figures 1 and 2, which are TikZ in the manuscript
source. `figures/make_strahl_table.py` writes Table 5 and `figures/stage44_target_contract.py`
writes Figure 11; both were missing until the last audit.

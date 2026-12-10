# FR-PWM: the code and the records behind the manuscript

Code for the manuscript on physics-informed core-edge reconstruction: the model, the archived records
behind every quantitative claim, and the checks over both.

| folder | content |
|---|---|
| `library/frpwm/` | the model: charge-state operators, transport and atomic solvers, inversion paths, world model, output contract, safety shield |
| `artefacts/` | records A1–A30, a SHA-256 manifest, the recomputed summaries and `PROVENANCE.md`, which maps each node to the script that wrote it |
| `examples/` | one runnable file per equation; each asserts the number the paper prints (`examples/README.md`) |
| `analysis/` | identifiability, ablation, contraction, timing, QP, conformal, bias-injection, spectral-provenance and crosscheck studies |
| `analysis/sdtif/` | the identifiability calculus of §3: Jacobian, whitened SVD, complete null space, target projection, nuisance profiling, robustness, state certificate, declared specifications |
| `figures/` | one script per figure, plus the tables and the temperature sweep |
| `tools/` | `check_manifest.py`, `verify_numbers.py`, `audit_independent.py`, `certificate_refusal.py`, `reference_audit.py`, `recompute_records.py`, `add_to_manifest.py`, `fetch_mast_level2.py`, `trace_scan.py` |
| `source_code/` | the study scripts kept from the development tree; they expect its layout, see `artefacts/PROVENANCE.md` |
| `tests/` | end-to-end checks: 12-step physical chain, common-cause injection, core contraction, real-shot demo, ablation, full flow, HIL bench, four observation sets |
| `configs/`, `environment/` | the safety-constraint registry and the environment record |

MIT licence; see `LICENSE`.

## Four commands

```bash
python3 tools/check_manifest.py                                  # every shipped record against its digest
python3 tools/verify_numbers.py --tex /path/to/frpwm_pst.tex     # every printed number against its record
for f in examples/ex*.py; do python3 "$f"; done                  # eight equations, self-asserting
python3 tools/trace_scan.py                                      # no comment that names the drafting process
```

The number gate reads only `artefacts/`. It was run from a clean copy of this repository with the external
record variables unset and reported `177/177 claims verified`: resolving a record never reaches into a
working tree, a stage directory or a home directory.

## Where each part of the paper lives

| paper | code | records |
|---|---|---|
| §2 architecture; charge-state moments, transport, atomic operators | `library/frpwm/physics/` (`concentration.py`, `transport.py`, `spectrum.py`, `wlines.py`, `adas.py`, `chords.py`) | A1–A2, A6 |
| §3 identifiability: whitened Jacobian (eq. 7), target indicator (eq. 12), Cramér–Rao bound (eq. 14) | `library/frpwm/physics/identifiability.py`, `physics/cr.py`, `analysis/sdtif/{core,benchmarks,plasma,specs}.py` | A22, A12, A3–A4, A21 |
| §3 state maps and grades over the (T_e, n_e) domain | `analysis/sdtif_run.py`, `figures/make_fig_state_maps.py` | A21, A22 |
| §4 state estimation, world model, out-of-domain gate (eqs. 34–35) | `library/frpwm/neural/` (`world.py`, `jepa.py`, `trm.py`, `upsse.py`), `invert/ood.py`, `invert/ood_fusion.py` | A28, A11, A8 |
| §4 output contract: supported / degraded / withheld / invalid | `library/frpwm/runtime/output_contract.py` | A17 |
| §5 safety shield: barrier admissibility (eq. 55), QP feasibility, WCET | `analysis/p0_admissibility.py`, `analysis/qp_feasibility.py`, `analysis/reference_cbf/`, `analysis/safety_wcet.py`, `library/frpwm/runtime/safety.py` | A23, A25, A15, A9–A10 |
| §6 protocol and frozen criteria | `configs/`, `library/frpwm/app/prereg.py`, `analysis/prereg_export.py` | A14, A13 |
| §7 inversion and reconstruction | `library/frpwm/invert/`, `source_code/audit_fig_tables.py`, `figures/` | A1–A2, A5, A7, A16, A18, A27 |
| §7 identifiability by stage, seven unknowns, coverage by regime | `analysis/stage64_seven_unknowns.py`, `analysis/stage65_populated_functional.py`, `analysis/stage67_coverage_by_regime.py` | A21 |
| §7 closed loop and model in the loop | `analysis/stage57_closed_loop.py`, `analysis/stage59_model_loop.py`, `library/frpwm/control/mpc.py` | A20 |
| §7 STRAHL comparison, nine cases | `analysis/ident_4combos.py`, `figures/make_strahl_table.py` | A29 |
| §7 spectral provenance, line instrumentation | `analysis/stage34_spectral_provenance.py` | A16 |
| §8 independent audit and the refusal certificate | `tools/audit_independent.py`, `tools/certificate_refusal.py` | A24, A25 |
| one equation at a time | `examples/` | A1–A2, A12, A23, A28, A29 |

## The records

| node | holds |
|---|---|
| A1–A2 | closure calibration; split-conformal rows, quantile and coverage |
| A3–A4 | the four observation sets; identifiability against a frozen threshold |
| A5 | MAST replay: 60-shot demo, 28-shot campaign, real spectra, post-lock checks |
| A6 | uncertainty budget and the b1/b2 statistics |
| A7 | recursive refinement: full-flow report, refinement logs |
| A8 | diagnostic ablation: nine module combinations, baseline estimator, fold splits |
| A9–A10 | WCET of the safety kernel; HIL step logs |
| A11 | rollout of the t³e⁴ trajectory |
| A12 | Fisher observation sets: Cramér–Rao grid, four observation sets with rank and conditioning |
| A13 | core contraction measurement |
| A14 | pre-registration lock |
| A15 | QP safety report and HIL step logs |
| A16 | spectral provenance: line centres, instrument width, JOREK state and coordinate records |
| A17 | output-contract target report |
| A18 | real-data crosscheck: width against T_i, loopback HIL, real input timing |
| A19 | certified residual bound and determinism replay |
| A20 | closed loop: replay plant, model in the loop |
| A21 | identifiability by stage: populated functional, seven unknowns, coverage by regime |
| A22 | the identifiability calculus: seven benchmarks, plasma cases, state maps |
| A23 | barrier admissibility: constants, Δ, required margin, sensitivity |
| A24 | independent audit report |
| A25 | certificate refusal |
| A26 | reference audit |
| A27 | real spectra search |
| A28 | world-model ablation, gated and ungated, in and out of distribution |
| A29 | STRAHL comparison rows, nine cases |
| A30 | pre-freeze P0 audit: blind test, CBF certificate, total identifiability, common mode, independent generator, bias injection |

## Regenerating a record

Each figure and table script reads its record from `artefacts/`, asserts the values it plots, and writes
into `$FRPWM_OUT` (default `generated/`). A mismatch stops it rather than producing a plausible figure.

```bash
python3 analysis/sdtif_run.py --skip-plasma   # the seven benchmarks, no external data
python3 analysis/sdtif_run.py                 # adds the plasma cases, needs ADAS_FULL and SPEC2CONC
python3 figures/make_table_sdtif.py           # the identifiability tables, from A22
python3 analysis/p0_admissibility.py          # the barrier breakpoints, from A23
python3 tools/fetch_mast_level2.py            # re-fetch the ten MAST shots (network and zstd)
```

## What runs with nothing installed

Two groups: scripts that need nothing beyond `numpy`, and scripts that stop with a sentence naming the
missing variable instead of substituting data. `examples/` is the first group in its entirety.

| group | scripts | what is missing |
|---|---|---|
| ADAS release | `analysis/stage53_certified_bound.py`, `stage55_determinism.py`, `stage57_closed_loop.py`, `stage59_model_loop.py`, `stage64_seven_unknowns.py`, `stage65_populated_functional.py`, `sdtif_run.py` | `ADAS_FULL` (the last only for its plasma cases; `--skip-plasma` runs the benchmarks alone) |
| ADAS and plasma_spec2conc | `figures/stage30_grid_crlb.py` | `ADAS_FULL`, `SPEC2CONC` |
| strahl-cpp build | `analysis/ident_4combos.py` | `STRAHL_CPP`, `STRAHL_ROOT` |
| the fairmast reader | `analysis/stage40_postlock_checks.py` | the `fairmast_zarr` module |
| network | `analysis/stage48_real_crosscheck.py`, `stage48b_width_vs_ti.py` | the public MAST store; each downloads ten discharges |
| machine-dependent | `analysis/wcet_upsse.py` | runs, and fails its own latency budget on a laptop, which is the honest result |

## Paths

`paths.py` resolves archived records under `artefacts/` and writes generated output to `$FRPWM_OUT`
(default `generated/`). External data that cannot be redistributed is read from an environment variable,
and the script stops with a message naming it: `ADAS_FULL`, `SPEC2CONC`, `STRAHL_ROOT`, `STRAHL_CPP`,
`MAST_GILE`, `TOKAMARK_DIR`.

`tools/verify_numbers.py` keeps a table mapping the scratch names the producing scripts used
(`stage14/audit.json`, `upsse/report.json` and so on) onto their archived copies, so the gate runs from a
clone. The table is the only place those names appear; a name that is neither archived nor mapped stops the
check instead of resolving to a look-alike.

## Known limits

* ADAS, SPEC2CONC, the STRAHL binary and the MAST level-2 files are not redistributable and are not here.
  Every record that depends on them ships its output, so the numbers stay checkable although the run does
  not.
* Case c9 of the STRAHL table (A29) needs the NEOART library. Its archived rows predate the
  per-charge-state fix and are not the printed row; the printed values come from a later run whose per-row
  output was not retained. `examples/ex07_strahl_cases.py` reports this instead of recomputing it.
* The scripts under `source_code/` were written against the development tree and expect its layout; they are
  kept so the algorithm behind each number can be read and re-pointed.
* JOREK is cited for a coordinate check that contributes no result; the recorded coordinates are in A16 and
  no code here calls JOREK.

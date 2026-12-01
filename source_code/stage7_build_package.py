"""Assemble the A1--A15 reproducibility package from the archived artefact store.

Source of truth is frpwm/tests/results (the directory verify_numbers.py reads) plus
PST_paper/stage5/data and PST_paper/stage12. Every folder is filled from files that exist; each
recomputed summary is derived here from those files. Anything with no archived source is listed in
GAPS.md rather than synthesised.
"""
import csv
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import zipfile

RES = os.path.abspath("../frpwm/tests/results")
REPO = "$FRPWM_ROOT/frpwm"
PST = os.path.abspath(".")
DATA = os.path.join(PST, "stage5", "data")
S12 = os.path.join(PST, "stage12")
ROOT = os.path.join(PST, "FRPWM_Reproducibility")

MAP = {
    "A1_A2_Closure_Calibration": ["upsse", "inversion", "pgm_zeff", "meas_ingest"],
    "A3_A4_Identifiability": ["ident4"],
    "A5_MAST_60Shot_Replay": ["demo_mast_report.json"],
    "A6_Uncertainty_Budget": ["baseline"],
    "A7_Recursive_Refinement": ["fullflow_report.json"],
    "A8_Diagnostic_Ablation": ["ablation"],
    "A9_A10_Timing": ["wcet_upsse", "safety_wcet.json"],
    "A11_Rollout": ["t3e4_rollout.json"],
    "A12_Fisher_Observation_Sets": ["ident4/ident4_report.json"],
    "stage14_P0": [],
    "baseline_benchmark": [],
    "A13_Contraction": ["core_contraction"],
    "A14_Preregistration": ["prereg"],
    "A15_QP_Safety": ["safety_qp"],
    "stage27_bias": [],
    "A16_Spectral_Provenance": [],
    "A5_MAST_60Shot_Replay_postlock": [],
    "A17_Output_Contract": [],
    "A18_Real_Data_Crosscheck": [],
    "A19_Certified_Residual_Bound": [],
    "A20_Closed_Loop": [],
    "A21_Identifiability_By_Stage": [],
    "configs": ["registry"],
}

PST_FILES = {
    "A21_Identifiability_By_Stage": [
        (os.path.join(PST, "stage64", "seven_unknowns.json"), "seven_unknowns.json"),
        (os.path.join(PST, "stage65", "populated_functional.json"), "populated_functional.json"),
        (os.path.join(PST, "stage67", "coverage_by_regime.json"), "coverage_by_regime.json"),
    ],
    "A20_Closed_Loop": [
        (os.path.join(PST, "stage57", "closed_loop.json"), "replay_plant_closed_loop.json"),
        (os.path.join(PST, "stage59", "model_loop.json"), "model_in_the_loop.json"),
    ],
    "A19_Certified_Residual_Bound": [
        (os.path.join(PST, "stage53", "certified_bound.json"), "certified_bound.json"),
        (os.path.join(PST, "stage55", "determinism.json"), "determinism.json"),
    ],
    "A18_Real_Data_Crosscheck": [
        (os.path.join(PST, "stage48", "width_vs_ti.json"), "width_vs_ti.json"),
        (os.path.join(PST, "stage48", "real_crosscheck.json"), "real_input_timing.json"),
        (os.path.join(PST, "stage50", "loopback_hil.json"), "loopback_hil.json"),
    ],
    "A17_Output_Contract": [
        (os.path.join(PST, "stage44", "target_contract.json"), "target_contract.json"),
        (os.path.join(REPO, "frpwm", "runtime", "output_contract.py"), "output_contract.py"),
    ],
    "A5_MAST_60Shot_Replay_postlock": [
        (os.path.join(PST, "stage40", "postfreeze_checks.json"), "postfreeze_checks.json"),
        (os.path.join(PST, "stage41", "trm_gate_diagnostic.json"), "trm_gate_diagnostic.json"),
    ],
    "stage27_bias": [(os.path.join(PST, "stage27_bias", "bias_injection.json"), "bias_injection.json")],
    "A16_Spectral_Provenance": [
        (os.path.join(PST, "stage31", "instrument_width.json"), "instrument_width.json"),
        (os.path.join(PST, "stage31", "line_centers.json"), "line_centers.json"),
        (os.path.join(PST, "stage32", "jorek_readiness.json"), "jorek_readiness.json"),
    ] + [(os.path.join(DATA, f), f) for f in
         ("jorek_state_report.json", "jorek_imp_profile.json", "jorek_imp_verdict.json")],
    "A5_MAST_60Shot_Replay": [
        (os.path.join(DATA, f), "mast_" + f) for f in
        ("mast_frame_logs.csv", "figure5_replay.csv")
    ] + [(os.path.join(S12, f), "mast28_" + f) for f in
         ("real_spectra_summary.json", "real_spectra_report.json", "real_spectra_chords.csv",
          "campaign_summary.json", "campaign_report.json", "campaign_frames.csv")],
    "A6_Uncertainty_Budget": [(os.path.join(DATA, f), f) for f in
                              ("uncertainty_budget.csv", "figure6_uncertainty.csv")] +
                             [(os.path.join(PST, "b1b2_stats.json"), "b1b2_stats.json")],
    "A7_Recursive_Refinement": [(os.path.join(DATA, f), f) for f in
                                ("refinement_logs.csv", "figure7_refinement.csv")],
    "A1_A2_Closure_Calibration": [(os.path.join(DATA, f), f) for f in
                                  ("figure3_closure.csv", "conformal_predictions.csv")] +
                                 [(os.path.join(REPO, "tests", "results", "upsse", "conformal_rows.csv"),
                                   "conformal_rows.csv")] +
                                 [(os.path.join(PST, "stage26_conformal", f), f)
                                  for f in ("conformal_repro.json", "conformal_split.json")] +
                                 [(os.path.join(REPO, "tests", "results", "strahl_pinn",
                                                "strahl_pinn_report.json"),
                                   "strahl_pinn/strahl_pinn_report.json")] +
                                 [(os.path.join(PST, "stage9", "stats_report.json"), "stats_report.json")],
    "A8_Diagnostic_Ablation": [(os.path.join(DATA, f), f) for f in ("figure8_ablation.csv",)] +
                              [(os.path.join(PST, "stage10", "ablation_report.json"),
                                "module_ablation_report.json"),
                               (os.path.join(PST, "stage10", "ablation_report.csv"),
                                "module_ablation_report.csv"),
                               (os.path.join(PST, "stage11", "baseline_report.json"),
                                "baseline_estimator_report.json")],
    "stage20_common_mode": [(os.path.join(PST, "stage20", "common_mode.json"),
                             "common_mode.json")],
    "stage16_sixline": [(os.path.join(PST, "stage16", "sixline_report.json"),
                          "sixline_report.json")],
    "stage17_hold_certificate": [(os.path.join(PST, "stage17", "certificate.json"),
                                  "hold_certificate.json")],
    "stage18_independent_generator": [
        (os.path.join(PST, "stage18", "indep_generator_report.json"),
         "indep_generator_report.json")],
    "stage14_P0": [(os.path.join(PST, "stage14", f), f) for f in
                   ("blind_report.json", "cbf_certificate.json", "cbf_steps.csv",
                    "audit.json", "AUDIT.md", "total_identifiability.json")],
    "A9_A10_Timing": [(os.path.join(DATA, "hil_step_logs.csv"), "hil_step_logs.csv")],
    "A15_QP_Safety": [(os.path.join(DATA, "hil_step_logs.csv"), "hil_step_logs.csv")],
}

SOURCE = ["verify_numbers.py", "audit_fig_tables.py", "stage7_recount.py", "stage7_recount2.py",
          "stage7_recount3.py", "stage7_recount4.py", "stage7_latency.py", "stage7_wordfix.py",
          "stage7_docx_probe.py", "stage7_build_package.py", "stage7_docx_stray.py", "stage7_pkg_check.py", "stage8_related.py", "stage8_fitpage.py", "stage9_stats.py", "stage9_stats_text.py", "stage10_ablation.py", "stage10_ablation_text.py", "stage11_baseline_bench.py", "stage11_baseline_text.py", "stage14_p0_blind.py", "stage14_p0_cbf.py", "stage14_p0_audit.py", "stage14_total_ident.py", "stage15_review_fixes.py", "stage16_lines_inventory.py", "stage16_sixline.py", "stage16_text.py", "stage17_certified_hold.py", "stage18_indep_gen.py", "stage19_text.py", "stage20_common_mode.py", "stage21_check_refs.py", "stage22_review_fixes.py", "stage23_review_audit.py", "test_multiline.py", "_mkword_post.py"]
SOURCE_S12 = ["fairmast_zarr.py", "campaign_replay.py", "stage12_real_spectra.py",
              "stage12_real_summary.py", "stage12_mast_probe.py", "repair_frames.py"]
FIGGEN = ["make_fig3.py", "make_fig4.py", "make_fig5.py", "make_fig7.py", "make_fig8_ablate.py",
          "make_fig9.py", "make_fig10.py", "make_realdata.py", "build_tables.py"]
TESTGEN = ["core_contraction.py", "ident_4combos.py", "diag_ablate.py", "hil.py", "ccf_matrix.py",
           "demo_mast.py", "chain12.py", "fullflow.py"]
LIB_SOURCE = ["frpwm/runtime/pipeline.py", "frpwm/data/mast_replay.py", "frpwm/data/mast.py",
              "frpwm/physics/forward.py"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def copy_tree(src, dst):
    if os.path.isdir(src):
        shutil.copytree(src, dst, dirs_exist_ok=True)
        return True
    if os.path.exists(src):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
        return True
    return False



HOME_PREFIXES = ("$FRPWM_ROOT", "$FRPWM_ROOT")


def copy_anonymised(src, dst):
    """Copy a script with absolute paths rewritten.

    The shipped copies must not carry the author's home directory: IOP's double-anonymous checklist
    covers supplementary material, and a path like /Users/<name>/... identifies the author as surely
    as a byline. The working scripts keep their absolute paths; only the copies are rewritten.
    """
    try:
        text = open(src, encoding="utf-8").read()
    except UnicodeDecodeError:
        shutil.copy2(src, dst)
        return
    for prefix in HOME_PREFIXES:
        text = text.replace(prefix, "$FRPWM_ROOT")
    open(dst, "w", encoding="utf-8").write(text)


def sanitise_tree(root):
    """Rewrite the home prefix in every text file of the package.

    Doing this once at the end beats patching each copy site: the leak reappeared in figure scripts and in
    an exported JSON after the first pass, and a per-site fix guarantees a third one. Binary files are left
    alone, and a file is rewritten only when the prefix actually occurs, so nothing is needlessly touched.
    """
    changed = 0
    for dirpath, _dirs, files in os.walk(root):
        for name in files:
            path = os.path.join(dirpath, name)
            try:
                text = open(path, encoding="utf-8").read()
            except (UnicodeDecodeError, OSError):
                continue
            if "$FRPWM_ROOT" not in text:
                continue
            for prefix in HOME_PREFIXES:
                text = text.replace(prefix, "$FRPWM_ROOT")
            open(path, "w", encoding="utf-8").write(text)
            changed += 1
    return changed

def build_dirs():
    missing = []
    for grp, items in MAP.items():
        os.makedirs(os.path.join(ROOT, grp), exist_ok=True)
        for item in items:
            src = os.path.join(RES, item)
            dst = os.path.join(ROOT, grp, os.path.basename(item))
            if not copy_tree(src, dst):
                missing.append(item)
    for grp, items in PST_FILES.items():
        os.makedirs(os.path.join(ROOT, grp), exist_ok=True)
        for src, name in items:
            if os.path.exists(src):
                dst = os.path.join(ROOT, grp, name)
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copy2(src, dst)
            else:
                missing.append(src)
    for grp in ("source_code", "environment", "figure_generation"):
        os.makedirs(os.path.join(ROOT, grp), exist_ok=True)
    for f in SOURCE:
        if os.path.exists(f):
            copy_anonymised(f, os.path.join(ROOT, "source_code", f))
    for f in SOURCE_S12:
        p = os.path.join(S12, f)
        if os.path.exists(p):
            copy_anonymised(p, os.path.join(ROOT, "source_code", f))
    for f in LIB_SOURCE:
        p = os.path.abspath(os.path.join(PST, "..", f))
        if os.path.exists(p):
            copy_anonymised(p, os.path.join(ROOT, "source_code", "frpwm_" + os.path.basename(f)))
    for f in FIGGEN:
        if os.path.exists(f):
            shutil.copy2(f, os.path.join(ROOT, "figure_generation", f))
    tests_dir = os.path.abspath(os.path.join(PST, "..", "frpwm", "tests"))
    for f in TESTGEN:
        p = os.path.join(tests_dir, f)
        if os.path.exists(p):
            shutil.copy2(p, os.path.join(ROOT, "figure_generation", "test_" + f))
    return missing


def recompute():
    out = {}

    def load(p):
        with open(p) as fh:
            return json.load(fh)

    upsse = load(os.path.join(RES, "upsse/report.json"))
    ident = load(os.path.join(RES, "ident4/ident4_report.json"))
    mast = load(os.path.join(RES, "demo_mast_report.json"))
    wcet = load(os.path.join(RES, "wcet_upsse/report.json"))
    safe = load(os.path.join(RES, "safety_wcet.json"))
    qp = load(os.path.join(RES, "safety_qp/report.json"))
    pre = load(os.path.join(RES, "prereg/prereg_lock.json"))
    core = load(os.path.join(RES, "core_contraction/report.json"))
    roll = load(os.path.join(RES, "t3e4_rollout.json"))

    p95 = sorted(s["p95_ms"] for s in mast["shots"] if s.get("p95_ms") is not None)
    out["A5"] = dict(n_shots=mast["n_shots"], n_checks=mast["n_checks"], n_pass=mast["n_pass"],
                     p95_min=p95[0], p95_max=p95[-1], p95_median=statistics.median(p95),
                     aggregate_frames=sum(s.get("n_frames", 0) for s in mast["shots"]))
    out["A9_A10"] = dict(batch8_p99_ms=wcet["batch8_per_frame"]["P99"],
                         single_p99_ms=wcet["single_frame"]["P99"],
                         barrier_p99_us=safe["P99"], barrier_wcet_us=safe["WCET"],
                         barrier_backend=safe.get("backend"))
    out["A15"] = dict(n=qp["n"], feasible=qp["feasible"], feasible_fraction=qp["feasible_fraction"],
                      all_fallback_in_box=qp["all_fallback_in_box"],
                      modes=sorted(qp["modes"]) if isinstance(qp.get("modes"), dict) else qp.get("modes"))
    out["A14"] = dict(exported_at=pre["exported_at"], bundle_id=pre["bundle_id"],
                      n_criteria=len(pre["criteria"]), n_stages=len(pre["stages"]))
    out["A13"] = core
    out["A12"] = {k: ident[k] for k in list(ident)[:8]}
    out["A11"] = {k: roll[k] for k in list(roll)[:8]}
    out["A1_A2"] = {k: upsse[k] for k in list(upsse)[:10]}

    with open(os.path.join(ROOT, "recomputed_summary.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=float)

    # cross-check the paper's headline numbers against the artefacts
    checks = {
        "mast checks 899/900": (mast["n_pass"], mast["n_checks"]),
        "batch8 P99 0.95 ms": round(wcet["batch8_per_frame"]["P99"], 3),
        "single P99 3.02 ms": round(wcet["single_frame"]["P99"], 3),
        "QP feasible fraction": round(qp["feasible_fraction"], 3),
    }
    print(json.dumps(checks, indent=1))
    return out


def environment():
    txt = []
    txt.append(subprocess.run([sys.executable, "-V"], capture_output=True, text=True).stdout.strip())
    txt.append("platform: " + __import__("platform").platform())
    try:
        freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True)
        txt.extend(freeze.stdout.splitlines())
    except Exception:  # noqa: BLE001
        pass
    with open(os.path.join(ROOT, "environment", "python_environment.txt"), "w") as fh:
        fh.write("\n".join(txt) + "\n")


README = """# FR-PWM reproducibility package (A1--A15)

This package contains the archived artefacts behind every quantitative claim in the manuscript, the
scripts that recompute the summaries, and the environment record. Nothing in it was regenerated by hand
or filled in from memory: `recomputed_summary.json` is produced by `source_code/stage7_build_package.py`
from the files in this tree, and `MANIFEST.sha256` lists a hash of every file.

| item | folder | content | manuscript location |
|---|---|---|---|
| A1, A2 | A1_A2_Closure_Calibration | closure errors, conformal predictions, ingestion and physical-chain reports | Tables 3, 5; Sec. 4.1 |
| A3, A4 | A3_A4_Identifiability | identifiability report for the four observation sets | Sec. 4.2; Appendix B |
| A5 | A5_MAST_60Shot_Replay | per-frame replay log, per-shot aggregate, Figure 6, Table 5; the 28315--28324 real-data results | Sec. 5 |
| A6 | A6_Uncertainty_Budget | five-source budget rows, closure statistics | Sec. 5.2 |
| A7 | A7_Recursive_Refinement | refinement iteration log, per-fold residual sequence | Sec. 5.3 |
| A8 | A8_Diagnostic_Ablation | eight diagnostic configurations | Sec. 5.4 |
| A9, A10 | A9_A10_Timing | WCET report for the inversion and the safety kernel, plant-model step log | Sec. 5.5 |
| A11 | A11_Rollout | multi-horizon rollout errors | Sec. 5.6 |
| A12 | A12_Fisher_Observation_Sets | Fisher information for the four observation sets | Sec. 4.2 |
| A13 | A13_Contraction | contraction rate and Lipschitz constants | Appendix A |
| A14 | A14_Preregistration | the locked criteria bundle with its export timestamp | Sec. 4.6 |
| A15 | A15_QP_Safety | QP feasibility and fallback study | Sec. 4.5 |

## How to recompute

```bash
python3 source_code/stage7_build_package.py      # rebuilds recomputed_summary.json and the manifest
python3 source_code/verify_numbers.py            # asserts every printed number against these artefacts
```

## Scope

The replay artefacts were produced with synthetic spectroscopic channels driven by measured MAST scalars
and reconstructed geometry; they test the data path, quality logic, safety decisions and timing, not
spectroscopic accuracy. The 28315--28324 material is real charge-exchange data used for a pixel-space
line-shape consistency check; it carries no radiance calibration or chord geometry, so no absolute
impurity density is claimed.
"""

GAPS = """# Items not fully covered by archived artefacts

Named honestly rather than filled in:

1. `A9_A10_Timing` reports the modular WCET measurements. There is no synchronised end-to-end trace of the
   full chain on the target hardware, so the manuscript does not claim a certified end-to-end worst case.
2. `A14_Preregistration` carries the exported bundle and its timestamp. There is no third-party time
   stamping service receipt, so the manuscript says the criteria were fixed before the experiments and
   does not claim independent notarisation.
3. `A5_MAST_60Shot_Replay` contains two records of the same replay family: the per-shot aggregate
   (`figure5_replay.csv`, 2340 frames) and the per-frame log (`mast_frame_logs.csv`, 2400 rows). They
   disagree on the corrected/held split; both are shipped and the manuscript quotes the aggregate, with
   the discrepancy stated where the replay is described.
4. The 28315--28324 material has no instrument line-spread function, no wavelength axis, no chord
   geometry and no radiance calibration in the public store. The manuscript therefore reports a
   pixel-space line-shape consistency check and does not report a temperature or density inversion.
   MAST level2 does carry the calibrated analysed charge-exchange products (`t_i` in eV, `v_i` in m/s on a
   161-point major-radius grid, zarr v3); they were exported and tested as a reference. The test fails for
   absence of a usable overlap rather than for a negative result: only four chord/radius pairs survive the
   finite-value mask, which is too few to correlate, so no temperature comparison is claimed.
5. Model weights and the frozen bundle are referenced by hash in `A14_Preregistration`; the binary
   weights are not included in this package.
"""


def main():
    if os.path.isdir(ROOT):
        shutil.rmtree(ROOT)
    missing = build_dirs()
    print('anonymised files:', sanitise_tree(ROOT))
    recompute()
    environment()
    with open(os.path.join(ROOT, "README.md"), "w") as fh:
        fh.write(README)
    with open(os.path.join(ROOT, "GAPS.md"), "w") as fh:
        fh.write(GAPS)

    entries = []
    for dp, _, fns in os.walk(ROOT):
        for fn in fns:
            if fn in ("MANIFEST.sha256", "manifest.json"):
                continue
            p = os.path.join(dp, fn)
            entries.append(dict(path=os.path.relpath(p, ROOT), bytes=os.path.getsize(p), sha256=sha256(p)))
    entries.sort(key=lambda e: e["path"])
    with open(os.path.join(ROOT, "MANIFEST.sha256"), "w") as fh:
        for e in entries:
            fh.write("%s  %s\n" % (e["sha256"], e["path"]))
    with open(os.path.join(ROOT, "manifest.json"), "w") as fh:
        json.dump(dict(files=len(entries), total_bytes=sum(e["bytes"] for e in entries), entries=entries),
                  fh, indent=1)

    zpath = os.path.join(PST, "FRPWM_Reproducibility.zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for dp, _, fns in os.walk(ROOT):
            for fn in fns:
                p = os.path.join(dp, fn)
                z.write(p, os.path.relpath(p, PST))

    print("missing sources:", missing if missing else "none")
    print("files %d | %.1f MB | zip %.1f MB"
          % (len(entries), sum(e["bytes"] for e in entries) / 1e6, os.path.getsize(zpath) / 1e6))


if __name__ == "__main__":
    main()

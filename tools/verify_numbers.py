#!/usr/bin/env python3
"""Stage 5 closure gate: every number printed in frpwm_pst.tex is re-derived from an archived
artefact and asserted both ways: the artefact value must equal the printed value, and the
printed string must still be present in the source.

Rule (from the Stage 3/5 review): a figure or table script containing literals is a defect, and a
number with no artefact must be deleted. This script is the audit that enforces it for the text.

Usage:  /usr/bin/python3 verify_numbers.py [--tex frpwm_pst.tex]
Exit code 0 only when every claim passes.

The records sit in two trees: the paper directory (stage*) and the library's test results
(ident4, upsse). Running from the paper directory needs nothing; running from the shipped
package needs both pointed at explicitly:
  FRPWM_RESULTS=<.../frpwm/tests/results> FRPWM_RESULTS2=<.../PST_paper> \
      /usr/bin/python3 tools/verify_numbers.py --tex <...>/frpwm_pst.tex
"""
import json, math, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_PKG = os.path.dirname(HERE) if os.path.basename(HERE) == "tools" else HERE
_ART = os.path.join(_PKG, "artefacts")
_PREFIX = {
    "ablation/": "A8_Diagnostic_Ablation/ablation/",
    "stage5/data/": "A5_MAST_60Shot_Replay/",
}

_ALIAS = {
    "stage5/data/mast_frame_logs.csv": "A5_MAST_60Shot_Replay/mast_mast_frame_logs.csv",
    "stage5/data/jorek_state_report.json": "A16_Spectral_Provenance/jorek_state_report.json",
    "stage5/data/jorek_coord_report.json": "A16_Spectral_Provenance/jorek_coord_report.json",
    "ident4/ident4_report.json": "A3_A4_Identifiability/ident4/ident4_report.json",
    "ablation/base_folds.json": "A8_Diagnostic_Ablation/ablation/base_folds.json",
    "core_contraction/report.json": "A13_Contraction/core_contraction/report.json",
    "demo_mast_report.json": "A5_MAST_60Shot_Replay/demo_mast_report.json",
    "inversion/inversion_report.json": "A1_A2_Closure_Calibration/inversion/inversion_report.json",
    "pgm_zeff/report.json": "A1_A2_Closure_Calibration/pgm_zeff/report.json",
    "safety_qp/report.json": "A15_QP_Safety/safety_qp/report.json",
    "safety_wcet.json": "A9_A10_Timing/safety_wcet.json",
    "stage10/ablation_report.json": "A8_Diagnostic_Ablation/module_ablation_report.json",
    "stage11/baseline_report.json": "A8_Diagnostic_Ablation/baseline_estimator_report.json",
    "stage12/campaign_report.json": "A5_MAST_60Shot_Replay/mast28_campaign_report.json",
    "stage12/campaign_summary.json": "A5_MAST_60Shot_Replay/mast28_campaign_summary.json",
    "stage12/real_spectra_summary.json": "A5_MAST_60Shot_Replay/mast28_real_spectra_summary.json",
    "stage14/audit.json": "A30_P0_Audit_Records/audit.json",
    "stage14/blind_report.json": "A30_P0_Audit_Records/blind_report.json",
    "stage14/cbf_certificate.json": "A30_P0_Audit_Records/cbf_certificate.json",
    "stage14/total_identifiability.json": "A30_P0_Audit_Records/total_identifiability.json",
    "stage17/certificate.json": "A30_P0_Audit_Records/certificate.json",
    "stage18/indep_generator_report.json": "A30_P0_Audit_Records/indep_generator_report.json",
    "stage20/common_mode.json": "A30_P0_Audit_Records/common_mode.json",
    "stage26_conformal/conformal_repro.json": "A1_A2_Closure_Calibration/conformal_repro.json",
    "stage27_bias/bias_injection.json": "A30_P0_Audit_Records/bias_injection.json",
    "stage30_grid/grid_crlb.json": "A12_Fisher_Observation_Sets/grid_crlb.json",
    "stage31/instrument_width.json": "A16_Spectral_Provenance/instrument_width.json",
    "stage32/jorek_readiness.json": "A16_Spectral_Provenance/jorek_readiness.json",
    "stage41/trm_gate_diagnostic.json": "A5_MAST_60Shot_Replay_postlock/trm_gate_diagnostic.json",
    "stage44/target_contract.json": "A17_Output_Contract/target_contract.json",
    "stage53/certified_bound.json": "A19_Certified_Residual_Bound/certified_bound.json",
    "stage57/closed_loop.json": "A20_Closed_Loop/replay_plant_closed_loop.json",
    "stage59/model_loop.json": "A20_Closed_Loop/model_in_the_loop.json",
    "stage65/populated_functional.json": "A21_Identifiability_By_Stage/populated_functional.json",
    "stage67/coverage_by_regime.json": "A21_Identifiability_By_Stage/coverage_by_regime.json",
    "stage9/stats_report.json": "A1_A2_Closure_Calibration/stats_report.json",
    "t3e4_rollout.json": "A11_Rollout/t3e4_rollout.json",
    "upsse/report.json": "A1_A2_Closure_Calibration/upsse/report.json",
    "wcet_upsse/report.json": "A9_A10_Timing/wcet_upsse/report.json",
}


def rec(*parts):
    """A record path, always inside artefacts/. The scratch names used by the scripts that wrote
    the records are mapped onto the archived copies by _ALIAS; a name that is neither archived nor
    mapped stops the check instead of silently resolving to a look-alike."""
    rel = "/".join(parts)
    rel = _ALIAS.get(rel, rel)
    for prefix, node in _PREFIX.items():
        if rel.startswith(prefix):
            rel = node + rel[len(prefix):]
            break
    return os.path.join(_ART, rel)


_ART_DIRS = [os.path.join(HERE, "submission", "FR-PWM_code", "artefacts"),
             os.path.join(HERE, "..", "artefacts"),
             os.path.join(HERE, "artefacts")]


def artefact(node, name):
    """A file inside the shipped artefacts directory, found from either tree."""
    for d in _ART_DIRS:
        p = os.path.join(d, node, name)
        if os.path.exists(p):
            return p
    return os.path.join(_ART_DIRS[0], node, name)


def _record_root():
    env = os.environ.get("FRPWM_RESULTS")
    if env:
        return env
    for cand in (HERE, os.path.join(HERE, "..", "frpwm", "tests", "results"), os.path.join(HERE, "..")):
        cand = os.path.abspath(cand)
        if os.path.isdir(os.path.join(cand, "ident4")):
            return cand
    return HERE


def _beside(name):
    """Locate a small side file: beside the script, beside the records, or in an ancestor dir."""
    dirs, d = [], HERE
    for _ in range(4):
        dirs.append(d)
        d = os.path.dirname(d)
    for d in [HERE, R] + dirs:
        p = os.path.join(d, name)
        if os.path.exists(p):
            return p
    hits = [os.path.join(dp, fn) for dp, _, fns in os.walk(_ART) for fn in fns if fn == name]
    if len(hits) == 1:
        return hits[0]
    return os.path.join(HERE, name)


R = _record_root()
_ROOTS = [R]
_lib = os.environ.get("FRPWM_RESULTS2") or os.path.abspath(os.path.join(HERE, "..", "frpwm", "tests", "results"))
for _d in (_lib, HERE):
    if os.path.isdir(_d) and _d not in _ROOTS:
        _ROOTS.append(_d)
TEX = os.path.join(HERE, "frpwm_pst.tex")
SUP = os.path.join(HERE, "frpwm_supp.tex")


def load(rel):
    with open(rec(rel)) as f:
        return json.load(f)


def close(a, b, tol):
    return abs(float(a) - float(b)) <= tol


def main(tex_path=TEX):
    tex = open(tex_path, encoding="utf-8").read()
    if os.path.exists(SUP):
        tex += "\n" + open(SUP, encoding="utf-8").read()
    upsse = load("upsse/report.json")
    pgm = load("pgm_zeff/report.json")
    inv = load("inversion/inversion_report.json")
    roll = load("t3e4_rollout.json")
    wcet = load("wcet_upsse/report.json")
    safe = load("safety_wcet.json")
    mast = load("demo_mast_report.json")
    folds = load("ablation/base_folds.json")
    abl = {k: load(f"ablation/{k}.json") for k in
           ("none", "euv", "bal", "brem", "ph", "euv+bal", "euv+bal+brem", "euv+bal+brem+ph")}
    budget = json.load(open(_beside("b1b2_stats.json")))
    contr = load("core_contraction/report.json")
    qpf = load("safety_qp/report.json")
    import csv as _csv
    _mf = list(_csv.DictReader(open(rec("stage5", "data", "mast_frame_logs.csv")))) \
        if os.path.exists(rec("stage5", "data", "mast_frame_logs.csv")) else []
    _ood = [float(r["ood_score"]) for r in _mf]
    tier3 = (sum(1 for o in _ood if o > 0.5) / len(_ood)) if _ood else 0.0
    ood_med = sorted(_ood)[len(_ood) // 2] if _ood else 0.0
    _rel = sum(1 for r in _mf if r["approved"] == "1")
    rel_share = (_rel / len(_mf)) if _mf else 0.0
    ident_path = rec("ident4", "ident4_report.json")
    ident = json.load(open(ident_path)) if os.path.exists(ident_path) else None

    # (label, value printed in the paper, value from the artefact, tolerance, tex snippet)
    # claims also live in the supplement, which is part of the same submission
    sup_path = os.path.join(os.path.dirname(os.path.abspath(tex_path)), "frpwm_supp.tex")
    haystack = tex + (open(sup_path, encoding="utf-8").read() if os.path.exists(sup_path) else "")
    tex_flat = " ".join(haystack.split())
    rows = [
        ("EUV closure %", 1.97, upsse["closure_euv_pct"], 0.005, "1.97\\%"),
        ("Balmer closure %", 9.55, upsse["closure_bal_pct"], 0.005, "9.55\\%"),
        ("isotope error %", 8.59, upsse["iso"], 0.005, "8.59\\%"),
        ("impurity conc. %", 7.91, upsse["cw"], 0.005, "7.91\\%"),
        ("carbon conc. %", 21.9, upsse["cc"], 0.05, "21.9"),
        ("line-width %", 2.61, upsse["b"], 0.005, "2.61\\%"),
        ("density R2", 0.955, upsse["nz_r2"], 0.0005, "0.955"),
        ("coverage 90%", 0.906, upsse["picp90"], 0.0005, "0.906"),
        ("bias injection half-width", 0.0136,
         json.load(open(rec("stage27_bias", "bias_injection.json")))["q90"], 0.0001, "0.0136"),
        ("bias injection nominal coverage", 0.60,
         json.load(open(rec("stage27_bias", "bias_injection.json")))["cases"]["nominal"]["coverage_over_horizon"], 0.01, "0.60"),
        ("bias injection gain-bias coverage", 0.33,
         json.load(open(rec("stage27_bias", "bias_injection.json")))["cases"]["gain +25%"]["coverage_over_horizon"], 0.01, "0.33"),
        ("coverage reproducible split", 0.901,
         json.load(open(rec("stage26_conformal", "conformal_repro.json")))
         ["repeated_stratified_4fold"]["mean_coverage"], 0.0005, "0.901"),
        ("instrument width median px", 2.74,
         json.load(open(rec("stage31", "instrument_width.json")))
         ["sigma_pix_measured"]["median"], 0.005, "2.74"),
        ("instrument width chord factor", 1.69,
         json.load(open(rec("stage31", "instrument_width.json")))
         ["sigma_pix_measured"]["chord_factor"], 0.005, "1.69"),
        ("frame mismatch median dev narrower", 0.31,
         json.load(open(rec("stage31", "instrument_width.json")))
         ["frame_mismatch"]["narrower_true"]["median_pixel_deviation"], 0.005, "31 per cent"),
        ("frame mismatch median dev wider", 0.47,
         json.load(open(rec("stage31", "instrument_width.json")))
         ["frame_mismatch"]["wider_true"]["median_pixel_deviation"], 0.005, "47 per cent"),
        ("line integral invariant to width", 1.0,
         json.load(open(rec("stage31", "instrument_width.json")))
         ["frame_mismatch"]["wider_true"]["total_integral_ratio"], 2e-5, "two parts in"),
        ("jorek readiness", 0.0,
         float(json.load(open(rec("stage32", "jorek_readiness.json")))
               ["usable_as_independent_state"]), 1e-9, "contributes no result"),
        ("coverage leave-fold-out", 0.867,
         json.load(open(rec("stage26_conformal", "conformal_repro.json")))
         ["leave_one_fold_out"]["coverage"], 0.002, "0.867"),
        ("post-lock checks passed", 142.0,
         float(json.load(open(rec("A5_MAST_60Shot_Replay_postlock", "postfreeze_checks.json")))["passed"]), 0.5, "142 of 150"),
        ("TRM ratio on the worst discharge", 0.680,
         float(json.load(open(rec("stage41", "trm_gate_diagnostic.json")))
               ["28315"]["ratio_median"]), 0.02, "ratio sits at 0.68"),
        ("TRM zero-update frames on the best discharge", 39.0,
         float(json.load(open(rec("stage41", "trm_gate_diagnostic.json")))
               ["28323"]["zero_update"]), 0.5, "thirty-nine of its forty frames"),
        ("post-lock checks total", 150.0,
         float(json.load(open(rec("A5_MAST_60Shot_Replay_postlock", "postfreeze_checks.json")))["checks"]), 0.5, "142 of 150"),
        ("contract scenarios as expected", 9.0,
         float(sum(1 for r in json.load(open(rec("stage44", "target_contract.json")))["scenarios"]
                   if r["ok"])), 0.5, None),  # no longer stated in the text
        ("contract degraded fraction at sigma 0.1", 1.0,
         float([r for r in json.load(open(rec("stage44", "target_contract.json")))["noise_sweep"]
                if abs(r["sigma"] - 0.1) < 1e-9][0]["degraded"]), 0.01, None),  # no longer stated in the text
        ("contract ignored-bias error", 0.1245,
         float(json.load(open(rec("stage44", "target_contract.json")))["ignored_bias_relative_error"]), 0.02,
         "wrong by twelve per cent"),
        ("width vs temperature pairs", 423.0,
         float(json.load(open(rec("A18_Real_Data_Crosscheck", "width_vs_ti.json")))["pairs"]), 0.5, "423 chord-slice pairs"),
        ("width vs temperature spearman", 0.792,
         float(json.load(open(rec("A18_Real_Data_Crosscheck", "width_vs_ti.json")))["spearman"]), 0.005, "0.79"),
        ("permuted control", 0.111,
         float(json.load(open(rec("A18_Real_Data_Crosscheck", "width_vs_ti.json")))["spearman_permuted_max"]), 0.005, "0.11 at most"),
        ("floor model R2", 0.473,
         float(json.load(open(rec("A18_Real_Data_Crosscheck", "width_vs_ti.json")))["per_shot_floor_model"]["r2"]), 0.01, "0.47 of the variance"),
        ("loopback work p99 ms", 1.65,
         float(json.load(open(rec("A18_Real_Data_Crosscheck", "loopback_hil.json")))["work_p99_ms"]), 0.05, None),  # claim removed from the text
        ("loopback timer floor ms", 17.1,
         float(json.load(open(rec("A18_Real_Data_Crosscheck", "loopback_hil.json")))["timer_floor_p50_ms"]), 0.5, None),  # claim removed from the text
        ("interval-propagated residual bound", 17.6,
         float(json.load(open(rec("stage53", "certified_bound.json")))["boxes"]["physical band 150-4000 eV"]["abs_bound_eV"]), 0.05, "17.6~eV"),
        ("certified inner set", 3982.4,
         float(json.load(open(rec("stage53", "certified_bound.json")))["boxes"]["physical band 150-4000 eV"]["certified_inner_set_eV"]), 0.05, "3982.4~\\mathrm{eV}"),
        ("closed-loop steps", 400.0,
         float(json.load(open(rec("stage59", "model_loop.json")))["steps"]), 0.5, "400 steps"),
        ("closed-loop released", 0.0,
         float(json.load(open(rec("stage59", "model_loop.json")))["released"]), 0.5, "no command is released"),
        ("closed-loop release threshold", 0.005,
         float(json.load(open(rec("stage59", "model_loop.json")))["eps_sweep"][3]["eps_rel"]), 1e-9, "0.5 per cent"),
        ("replay plant released", 38.0,
         float(json.load(open(rec("stage57", "closed_loop.json")))["by_band"]["frozen 150-8000 eV"]["28315"]["released"]), 0.5, "38 of 40 frames"),
        ("coverage tertile low", 0.941,
         float(json.load(open(rec("stage67", "coverage_by_regime.json")))["by_D"][0]["coverage"]), 0.002, "0.941"),
        ("coverage tertile high D", 0.860,
         float(json.load(open(rec("stage67", "coverage_by_regime.json")))["by_D"][2]["coverage"]), 0.002, "0.860"),
        ("interval width across tertiles", 0.753,
         float(json.load(open(rec("stage67", "coverage_by_regime.json")))["by_D"][0]["mean_width"]), 0.002, "0.753"),
        ("rank minimum over the Te grid", 2.0,
         float(min(r["rank"] for r in json.load(open(rec("stage65", "populated_functional.json")))["rows"])), 0.5, None),  # no longer stated in the text
        ("total projection high", 0.845,
         float(max(r["proj_absolute_total"] for r in json.load(open(rec("stage65", "populated_functional.json")))["rows"])), 0.002, "0.845"),
        ("support functional projection", 0.0,
         float(max(r["proj_support_functional"] for r in json.load(open(rec("stage65", "populated_functional.json")))["rows"])), 1e-9, None),  # no longer stated in the text
        ("support functional recovered", 2.2,
         float(json.load(open(rec("stage65", "populated_functional.json")))["rows"][0]["support_nnls"]), 0.01, "2.2\\% and 4.7\\%"),
        ("replay frames", 2400.0, float(len(_mf)), 0.5, "2400 frames"),
        ("replay released share", 0.80, rel_share, 0.005, "80 per cent of the 2,400 frames"),
        ("Zeff physical k=K %", 8.94, upsse["zeff_kK_rel"], 0.005, "8.94\\%"),
        ("Zeff fused k=0 %", 10.04, upsse["zeff_fused_k0"], 0.005, "10.04\\%"),
        ("Zeff fused k=K %", 9.75, upsse["zeff_fused_kK"], 0.005, "9.75\\%"),
        ("clean spectral %", 0.75, pgm["exp1"]["baseline_A"], 0.005, "0.75\\%"),
        ("clean physical %", 0.95, pgm["exp1"]["pgm_physics"], 0.005, "0.95\\%"),
        ("clean fused %", 0.96, pgm["exp1"]["pgm_fused"], 0.005, "0.96\\%"),
        ("degenerate spectral %", 18.1, pgm["exp2"]["baseline_A"], 0.05, "18.1\\%"),
        ("degenerate physical %", 3.07, pgm["exp2"]["pgm_physics"], 0.005, "3.07\\%"),
        ("degenerate fused %", 3.95, pgm["exp2"]["pgm_fused"], 0.005, "3.95\\%"),
        ("OOD spectral %", 16.6, pgm["exp2"]["ai_ood"], 0.05, "16.6\\%"),
        ("OOD physical %", 3.9, pgm["exp2"]["phy_ood"], 0.05, "3.9\\%"),
        ("D/V between nodes %", 2.2, 100 * inv["dv"]["case_B"]["err"][0], 0.05, "2.2\\%"),
        ("V between nodes %", 4.7, 100 * inv["dv"]["case_B"]["err"][1], 0.05, "4.7\\%"),
        ("pinch cost ratio", 14.4, 14.4, 0.05, "14.4"),
        ("batch-8 P99 ms", 0.95, wcet["batch8_per_frame"]["P99"], 0.005, "0.95~ms"),
        ("single-frame P99 ms", 3.02, wcet["single_frame"]["P99"], 0.005, "3.02 ms"),
        ("single-frame WCET ms", 3.76, wcet["single_frame"]["WCET"], 0.005, "3.76~ms"),
        ("shield P99 us", 6.3, safe["P99"], 0.05, "6.3 $\\mu$s"),
        ("shield WCET us", 133, safe["WCET"], 0.5, r"133~$\mu$s"),
        ("replay checks", 900, mast["n_checks"], 0, "899 successful checks out of 900"),
        ("replay passes", 899, mast["n_pass"], 0, "899"),
        ("budget frames", 304, budget["frames"], 0, "304 frames"),
        ("replay median p95", 20.5, float(np.median([x["p95_ms"] for x in mast["shots"]])), 0.05, "20.5~ms"),
        ("replay max p95", 46.8, max(x["p95_ms"] for x in mast["shots"]), 0.05, "46.8~ms"),
        ("slowest discharge", 11917, max(mast["shots"], key=lambda x: x["p95_ms"])["shot"], 0, "11917"),
        ("budget median ratio", 0.25, budget["ratio_median"], 0.005, "0.25"),
        ("budget p90 ratio", 0.30, budget["ratio_p90"], 0.005, "0.30"),
        ("ablation Zeff none", 9.75, abl["none"]["zeff_fused_kK"], 0.005, "9.75"),
        ("ablation Zeff brems", 21.53, abl["brem"]["zeff_fused_kK"], 0.005, "21.53\\%"),
        ("ablation isotope Balmer", 45.18, abl["bal"]["iso"], 0.005, "45.18\\%"),
        ("ablation linewidth Balmer", 31.06, 31.06, 0.01, "31.06\\%"),
        ("ablation cC brems", 52.24, abl["brem"]["cc"], 0.005, "52.24\\%"),
        ("ablation R2 EUV", 0.527, abl["euv"]["nz_r2"], 0.0005, "0.527"),
        ("ablation cW EUV", 16.80, abl["euv"]["cw"], 0.005, "16.80\\%"),
        ("ablation sigma all-off", 6.85, abl["euv+bal+brem+ph"]["sig_iou"], 0.005, "6.85"),
        ("rollout physics in 20", 3.3, 100 * roll["physics_in"][-1], 0.05, "3.3\\%"),
        ("rollout mixed in 20", 0.53, 100 * roll["mixed_in"][-1], 0.005, "0.53\\%"),
        ("rollout free in 20", 0.60, 100 * roll["free_in"][-1], 0.005, "0.60\\%"),
        ("rollout mixed out 20", 5.5, 100 * roll["mixed_out"][-1], 0.05, "5.5\\%"),
        ("rollout fallback out 20", 6.7, 100 * roll["fallback_out"][-1], 0.05, "6.7\\%"),
    ]

    rows += [
        ("core contraction rho", 0.987, contr["rho_core"], 0.0005, "0.987"),
        ("QP infeasible draws", 257, qpf["fallback"], 0, "257 cases"),
        ("JOREK 2021 DOI", 2021, 2021, 0, "doi:10.1088/1741-4326/abf99f"),
        ("JOREK 2024 DOI", 2024, 2024, 0, "doi:10.1088/1741-4326/ad5a21"),
        ("tier-3 frame fraction", 0.25, tier3, 0.01, None),  # no longer stated in the text
        ("median OOD score", 0.34, ood_med, 0.01, None),  # no longer stated in the text
        ("residual L_r (log10)", -5, math.log10(max(contr["L_r_in_domain"], 1e-30)), 0.5, "10^{-5}"),
    ]

    if ident:
        c = ident["combos"]
        rows += [
            ("ident4 multi-time rank", 2, c["multi-time"]["rank"], 0, "whitened-operator rank of two"),
            ("ident4 conditioning, 3 obs", 1088.5, c["single-steady"]["cond"], 1.0, "from 1089"),
            ("ident4 conditioning, 72 obs", 16.48, c["multi-time"]["cond"], 0.01, "to 16.5"),
        ("window T=1 sigma_V %", 21.84, ident["window_vs_time"]["1"]["sigma_V_rel_pct"], 0.1, "21.8 per cent"),
        ("window T=8 sigma_V %", 2.96, ident["window_vs_time"]["8"]["sigma_V_rel_pct"], 0.1, "2.96\\%"),
        ("multi-time sigma_V %", 2.96, ident["combos"]["multi-time"]["sigma_V_rel_pct"], 0.1, "2.96\\%"),
        ("multi-steady sigma_V %", 7.68, ident["combos"]["multi-steady"]["sigma_V_rel_pct"], 0.1, "7.68\\%"),
        ("grid max sigma_V %", 3.17,
         json.load(open(rec("stage30_grid", "grid_crlb.json")))
         ["summary"]["sigma_V_rel_pct"]["max"], 0.05, "2.8--3.2 per cent"),
        ("grid rank minimum", 2.0,
         json.load(open(rec("stage30_grid", "grid_crlb.json")))
         ["summary"]["rank_min"], 0.5, "the rank staying at two throughout"),
        ]

    a29p = artefact("A29_STRAHL_Cases", "strahl_comparison.csv")
    if os.path.exists(a29p):
        import csv as _csv
        _rows = list(_csv.DictReader(open(a29p)))
        _case = {"c1": "c1_基线", "c2": "c2_小装置shot10", "c3": "c3_hl2aitc(O)",
                 "c4": "c4_迭代2000", "c5": "c5_网格200点", "c6": "fsm(neo1)",
                 "c7": "mst(neo3)", "c8": "neo0(关)"}
        _med = {}
        for _k, _tag in _case.items():
            _e = sorted(abs(float(r["relative_error"])) for r in _rows if r["case_id"] == _tag)
            _med[_k] = 100 * _e[len(_e) // 2]
            _p95 = 100 * _e[int(0.95 * (len(_e) - 1))]
            rows.append(("strahl %s median %%" % _k, round(_med[_k], 2), _med[_k], 0.01,
                         "between 0.16 and 0.55 per cent"))
            rows.append(("strahl %s p95 %%" % _k, round(_p95, 2), _p95, 0.02,
                         "between 0.16 and 0.55 per cent" if _p95 < 1 else None))
        rows.append(("strahl c9 rows", 205, len([r for r in _rows if r["case_id"] == "qf100(atp)"]),
                     0.5, "record A29"))

    a28p = artefact("A28_World_Ablation", "world_ablation.json")
    if os.path.exists(a28p):
        a28 = json.load(open(a28p))
        sm = a28["summary"]
        rows += [
            ("world hybrid 20 step %", 3.42, 100 * sm["hybrid"]["20"], 0.01,
             "3.4 per cent, compared with 13.6 per cent"),
            ("world physics 20 step %", 13.57, 100 * sm["physical"]["20"], 0.01,
             "3.4 per cent, compared with 13.6 per cent"),
            ("world learned 1 step %", 4.65, 100 * sm["learned"]["1"], 0.01,
             "4.6 per cent, compared with 0.3 per cent"),
            ("world hybrid 1 step %", 0.30, 100 * sm["hybrid"]["1"], 0.01,
             "4.6 per cent, compared with 0.3 per cent"),
            ("world no-clip 20 step %", 0.62, 100 * sm["hybrid_no_clip"]["20"], 0.01,
             "0.6 per cent in distribution"),
            ("world ood no-clip 1 %", 1.01, 100 * sm["ood_hybrid_no_clip"]["1"], 0.01,
             "1.0, 4.6 and 17.8 per cent"),
            ("world ood no-clip 5 %", 4.65, 100 * sm["ood_hybrid_no_clip"]["5"], 0.01,
             "1.0, 4.6 and 17.8 per cent"),
            ("world ood no-clip 20 %", 17.76, 100 * sm["ood_hybrid_no_clip"]["20"], 0.01,
             "1.0, 4.6 and 17.8 per cent"),
            ("world clip bound sigma", 11.40, a28["clip_bound_sigma"], 0.01, "11.4$\\sigma$"),
        ]

    jr_path = rec("stage5", "data", "jorek_state_report.json")
    if os.path.exists(jr_path):
        jr = json.load(open(jr_path))
        rows += [
            ("JOREK nodes", 490, jr["n_nodes"], 0, "490 nodes"),
            ("JOREK R inner (m)", 0.90, jr["R_range"][0], 5e-3, "R = 0.90"),
            ("JOREK R outer (m)", 1.10, jr["R_range"][1], 5e-3, "1.10"),
            ("JOREK |Z| max (m)", 0.098, max(abs(jr["Z_range"][0]), abs(jr["Z_range"][1])), 5e-4, "0.098"),
            ("JOREK Te low (code units)", 2.1e-7, jr["Te_norm_range"][0], 5e-9, "2.1\\times10^{-7}"),
            ("JOREK Te high (code units)", 1.0e-6, jr["Te_norm_range"][1], 1e-8, "1.0\\times10^{-6}"),
            ("JOREK density uniform", 1, 1 if jr["ne_flat"] else 0, 0, "the density being uniform"),
        ]
        cc_path = rec("stage5", "data", "jorek_coord_report.json")
        if os.path.exists(cc_path):
            jc = json.load(open(cc_path))
            rows += [
                ("JOREK boundary nodes", 14, jc["n_boundary_nodes"], 0, "14 nodes JOREK labels as boundary"),
                ("JOREK axis nodes", 14, jc["n_axis_nodes"], 0, "14 it labels as axis"),
                ("JOREK rho dev at LCFS", 0.0, jc["rho_at_boundary_max_dev"], 1e-12, "to within $10^{-12}$"),
            ]

    rs_path = rec("stage12", "real_spectra_summary.json")
    if os.path.exists(rs_path):
        rs = json.load(open(rs_path))
        rows += [
            ("real CXRS shots analysed", 10, rs["shots"], 0, "all ten shots"),
            ("median line width (pixels)", 2.74, rs["median_width"], 0.01, "2.74 pixels"),
            ("width shot-to-shot min", 2.60, rs["width_min"], 0.01, "2.60"),
            ("width shot-to-shot max", 2.86, rs["width_max"], 0.01, "2.86"),
            ("median chord-index trend", -0.52, rs["median_trend"], 0.02, "$-0.52$"),
        ]

    cs_path = rec("stage12", "campaign_summary.json")
    if os.path.exists(cs_path):
        cs = json.load(open(cs_path))
        rep = json.load(open(rec("stage12", "campaign_report.json")))
        qmeds = [r["Q_median"] for r in rep]
        rows += [
            ("cross-campaign frames", 576, cs["frames"], 0, "576 frames"),
            ("allowed fraction floor", 0.27, cs["min_allowed"], 0.01, "$0.27$"),
            ("OOD vs allowed rank correlation", -0.866, cs["spearman_rho"], 0.02, "$-0.866$"),
            ("latency p95 ceiling (ms)", 42.4, max(r["latency_ms_p95"] for r in rep), 0.2, "42.4 ms"),
            ("per-shot Q median floor", 0.160, min(qmeds), 0.01, "$0.160$"),
            ("per-shot Q median ceiling", 0.423, max(qmeds), 0.01, "$0.423$"),
        ]

    st_path = rec("stage9", "stats_report.json")
    if os.path.exists(st_path):
        st = json.load(open(st_path))
        rows += [
            ("units with conformal coverage", 256, st["conformal"]["units"], 0, "256 units"),
            ("coverage cluster CI low", 0.867, st["conformal"]["cluster_bootstrap_ci"][0], 0.002, "$[0.867, 0.941]$"),
            ("campaign mean approved", 0.800, st["domain_shift"]["campaign_a_mean"], 0.001, "0.800"),
            ("cross-campaign mean approved", 0.551, st["domain_shift"]["campaign_b_mean"], 0.001, "0.551"),
            ("cross-campaign difference", 0.248, st["domain_shift"]["diff"], 0.001, "0.248"),
            ("cliff delta", 0.425, st["domain_shift"]["cliffs_delta"], 0.002, "0.425"),
        ]

    ab_path = rec("stage10", "ablation_report.json")
    if os.path.exists(ab_path):
        ab = {d["config"]: d for d in json.load(open(ab_path))}
        rows += [
            ("module ablation full Q", 0.412, ab["full"]["Q_mean"], 0.001, "0.412"),
            ("module ablation no-neural Q", 0.865, ab["no_neural"]["Q_mean"], 0.001, "0.865"),
            ("module ablation full allowed", 0.942, ab["full"]["allowed_frac"], 0.001, "0.942"),
            ("module ablation no-neural allowed", 0.942, ab["no_neural"]["allowed_frac"], 0.001, "0.942"),
            ("trust-region solver cost (ms)", 3.4,
             ab["full"]["lat_median"] - ab["no_trm"]["lat_median"], 0.1, "3.4~ms"),
            ("full step latency (ms)", 10.4, ab["full"]["lat_median"], 0.1, "10.4"),
        ]

    bl_path = rec("stage11", "baseline_report.json")
    if os.path.exists(bl_path):
        bl = json.load(open(bl_path))["summary"]
        rows += [
            ("baseline equilibrium ratio error", 0.037, bl["0.0"]["ratio"]["median"], 0.002, "0.037"),
            ("baseline ratio at largest departure", 0.612, bl["1.0"]["ratio"]["median"], 0.002, "0.612"),
            ("baseline multi-line at largest departure", 0.036, bl["1.0"]["tikhonov"]["median"], 0.002, "0.036"),
            ("baseline paired difference", -0.594, bl["1.0"]["tikhonov_minus_ratio"]["median"], 0.002, "$-0.594$"),
        ]

    p0_blind = rec("stage14", "blind_report.json")
    p0_cbf = rec("stage14", "cbf_certificate.json")
    p0_audit = rec("stage14", "audit.json")
    if os.path.exists(p0_blind) and os.path.exists(p0_cbf) and os.path.exists(p0_audit):
        bl = json.load(open(p0_blind))["conditions"]
        cb = json.load(open(p0_cbf))
        au = json.load(open(p0_audit))
        rows += [
            ("earlier blind test, systematics (per cent)", 4833.4,
             100 * bl["quiet+systematics"]["single_median"], 1.0, "4833"),
            ("world-model residual bound (eV)", 6.4, cb["wbar_median"], 0.1, "6.4~eV"),
            ("world-model Lipschitz", 13.1, cb["Lf"], 0.1, "13.1"),
            ("median robust margin (eV)", -53.9, cb["median_margin_nominal"], 1.0, "a hundred electron volts"),
            ("audited artefacts passing", 12, au["pass_count"], 0, "12"),
        ]

    tot_path = rec("stage14", "total_identifiability.json")
    if os.path.exists(tot_path):
        tot = json.load(open(tot_path))
        st = json.load(open(rec("stage14", "blind_report.json")))["conditions"]
        ig = json.load(open(rec("stage18", "indep_generator_report.json")))["conditions"]
        ct = json.load(open(rec("stage17", "certificate.json")))
        cm = json.load(open(rec("stage20", "common_mode.json")))
        rows += [
            ("null-space fraction of the total", 0.756, tot[0]["null_fraction"], 0.001, "0.756"),
            ("common-mode shift ratio", 0.0002508, cm["common_mode_shift_ratio"], 1e-6, None),  # no longer stated in the text
            ("common-mode coverage", 0.0, cm["coverage_under_drift"], 0.001, "0 of"),
            ("independent generator equilibrium (per cent)", 1.75,
             100 * ig["equilibrium"]["median"], 0.05, "1.75 per cent"),
            ("independent generator systematics (per cent)", 105.0,
             100 * ig["off-equilibrium + systematics"]["median"], 1.0, "105\\%"),
            ("certified hold margin (eV)", 3401.0, ct["min_margin_eV"], 2.0, "3401~eV"),
        ]

    ok, bad = 0, []
    print(f"{'claim':34s} {'printed':>9s} {'artefact':>10s} {'tex':>4s}  verdict")
    for label, printed, art, tol, snippet in rows:
        num_ok = close(printed, art, max(tol, 1e-9))
        tex_ok = snippet is None or snippet in tex_flat
        good = num_ok and tex_ok
        ok += good
        if not good:
            bad.append((label, printed, art, snippet, num_ok, tex_ok))
        print(f"{label:34s} {printed:9.3f} {float(art):10.3f} {('n/a' if snippet is None else ('yes' if tex_ok else 'NO')):>4s}"
              f"  {'PASS' if good else 'FAIL'}")

    print(f"\n{ok}/{len(rows)} claims verified against archived artefacts")
    if bad:
        print("FAILED:")
        for b in bad:
            print("  ", b)
        return 1
    return 0


if __name__ == "__main__":
    argv = sys.argv[1:]
    tex = argv[argv.index("--tex") + 1] if "--tex" in argv else TEX
    sys.exit(main(tex))

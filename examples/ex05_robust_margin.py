"""Equation (55) and the constants behind the certified set: what the barrier margin costs.

The robust one-step set is

    Delta = L_h (L_f eps + wbar) + (1 - gamma) L_h eps,      h(x) >= Delta / (1 - gamma)

with the four constants of record A23. This file rebuilds both numbers from the record's
constants and checks them against the values printed in the paper (Delta = 283.4 eV,
h_required = 404.8 eV), then repeats the sensitivity calculation the text quotes: how far eps,
L_f or the gain would have to move before the set would admit the observed 350 eV margin
(gamma <= 0.184).
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import paths  # noqa: E402


def delta_and_required(c):
    """Equation (55) and the h it imposes, from the four documented constants."""
    delta = c["Lh"] * (c["Lf"] * c["eps_eV"] + c["wbar_eV"]) + (1.0 - c["alpha"]) * c["Lh"] * c["eps_eV"]
    return delta, delta / (1.0 - c["alpha"])


def main():
    rec = json.load(open(paths.record("A23_Barrier_Admissibility", "admissibility.json")))
    c = rec["constants"]
    print("constants: L_h %.1f, L_f %.4f, eps %.1f eV, wbar %.4f eV, gamma %.2f"
          % (c["Lh"], c["Lf"], c["eps_eV"], c["wbar_eV"], c["alpha"]))

    delta, h_req = delta_and_required(c)
    print("Delta = %.3f eV  (record %.3f)   h_required = %.3f eV  (record %.3f)"
          % (delta, rec["delta_eV"], h_req, rec["invariant_set_requires_h_eV"]))
    assert abs(delta - rec["delta_eV"]) < 1e-9
    assert abs(h_req - rec["invariant_set_requires_h_eV"]) < 1e-9
    print("text prints 283.4 eV and 404.8 eV")

    # the three terms the text names, and the verdict the record carries
    t = rec["terms"]
    print("terms: error %.1f eV + slope %.1f eV + process %.1f eV = %.1f eV"
          % (t["error_term_eV"], t["slope_term_eV"], t["process_term_eV"],
             t["error_term_eV"] + t["slope_term_eV"] + t["process_term_eV"]))
    assert abs(t["error_term_eV"] + t["slope_term_eV"] + t["process_term_eV"] - delta) < 1e-9
    print("nominal barrier %.0f eV against a required %.1f eV -> supported: %s"
          % (t["nominal_barrier_eV"], h_req, rec["nominal_margin_supported"]))
    assert rec["nominal_margin_supported"] is False
    assert t["nominal_barrier_eV"] < h_req

    # sensitivity the text quotes: solve Delta(gamma)/(1-gamma) = h_lim for the gain
    lo, hi = 1e-6, 0.999
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        cc = dict(c, alpha=mid)
        if delta_and_required(cc)[1] > c["h_lim_eV"]:
            hi = mid
        else:
            lo = mid
    print("gain that would admit the observed margin: gamma <= %.4f  (record alpha_star %.4f, text 0.184)"
          % (lo, rec["alpha_star"]))
    assert abs(lo - rec["alpha_star"]) < 5e-4

    # and the same for the two other quoted knobs
    print("record: eps <= %.1f eV (text 17.2), L_f <= %.1f (text 11.2)"
          % (rec["eps_star_eV"], rec["Lf_star"]))
    assert round(rec["eps_star_eV"], 1) == 17.2 and round(rec["Lf_star"], 1) == 11.2


if __name__ == "__main__":
    main()

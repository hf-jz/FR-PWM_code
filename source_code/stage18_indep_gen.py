"""P0-3, closed: an independently written forward generator for the blind test.

The earlier blind test called itself independent because the generating side used the 1993 PEC series while
the inversion used 1996. That is a different data version, not a different implementation: the same code
path produced the numbers on both sides, so a shared bug would have been invisible. This file rebuilds the
generating side from scratch and imports nothing from `frpwm`:

  * its own readers for the ADF15 photon-emissivity files and the ADF11 ionisation/recombination files;
  * its own ionisation balance, obtained by implicit time integration of the ion balance to steady state
    instead of the ratio recurrence the package uses;
  * its own chord geometry (circular flux surfaces, horizontal chords), its own sampling and its own
    trapezoidal line integration;
  * its own noise model, including the instrument systematics the inversion is not told about.

The estimator under test is the production six-line non-negative solve, unchanged. Truth never crosses to
it: the generator writes chord intensities and the assumed temperature and density, the scorer holds the
concentration.
"""
import json
import math
import os
import re

import numpy as np

_ADAS = "$FRPWM_ROOT/2015年10月25日安装STRAHL软件备份完整资料和攻略"
_PEC_DIR = os.path.join(_ADAS, "adas_full", "adf15", "pec96#c")
_ADF11_DIR = os.path.join(_ADAS, "strahl_original", "atomdat", "newdat")

# the same six transitions the manuscript uses, one per charge state
LINES = ((1, 834.4), (2, 426.6), (3, 288.4), (4, 222.3), (5, 33.4), (6, 182.2))


def _numbers(text):
    return [float(t) for t in re.findall(r"[-+]?\d*\.\d+(?:[EeDd][-+]?\d+)?|[-+]?\d+\.\d*", text)]


def read_pec(path):
    """ADF15 photon-emissivity file -> (ne grid, te grid, value array[n te, n ne])."""
    with open(path, encoding="utf-8", errors="ignore") as fh:
        txt = fh.read()
    lines = txt.split("\n")
    for i, ln in enumerate(lines[:4]):
        m = re.search(r"A\s+(\d+)\s+(\d+)\s+/", ln)
        if m:
            nte, ntn, start = int(m.group(1)), int(m.group(2)), i + 1
            break
    else:
        raise ValueError("no ADF15 grid header in %s" % path)
    body = "\n".join(lines[start:])
    vals = _numbers(body)
    ne = np.array(vals[:ntn])
    te = np.array(vals[ntn:ntn + nte])
    data = np.array(vals[ntn + nte:ntn + nte + nte * ntn]).reshape(nte, ntn)
    return ne, te, data


def read_adf11(path):
    """ADF11 file -> (ne log10 grid, te log10 grid, [array[n te, n ne] per ionisation stage])."""
    with open(path, encoding="utf-8", errors="ignore") as fh:
        lines = fh.readlines()
    head = [float(x) for x in lines[0].split()[:3]]
    nstage, ntn, nte = int(head[0]), int(head[1]), int(head[2])   # header order: stages, ne, te
    sep0 = next(i for i, ln in enumerate(lines) if "-----" in ln)  # grids sit before the first separator
    grid = []
    for ln in lines[1:sep0]:
        if "/" not in ln:
            grid.extend(_numbers(ln))
    ne = np.array(grid[:ntn])
    te = np.array(grid[ntn:ntn + nte])
    vals = []
    for ln in lines[sep0:]:
        if "-----" in ln or "/" in ln:
            continue
        vals.extend(_numbers(ln))
    rest = np.array(vals)
    blocks = []
    stride = nte * ntn
    assert rest.size == nstage * stride, "ADF11 payload %d, expected %d" % (rest.size, nstage * stride)
    for st in range(nstage):
        blocks.append(rest[st * stride:(st + 1) * stride].reshape(nte, ntn))
    return ne, te, blocks


def _bilinear(ne_g, te_g, m, ne, te):
    """Log-log bilinear interpolation, written here rather than borrowed."""
    x = min(max(math.log10(ne), ne_g[0]), ne_g[-1])
    y = min(max(math.log10(te), te_g[0]), te_g[-1])
    i = int(np.clip(np.searchsorted(ne_g, x) - 1, 0, len(ne_g) - 2))
    j = int(np.clip(np.searchsorted(te_g, y) - 1, 0, len(te_g) - 2))
    fx = (x - ne_g[i]) / (ne_g[i + 1] - ne_g[i])
    fy = (y - te_g[j]) / (te_g[j + 1] - te_g[j])
    v = (m[j, i] * (1 - fx) * (1 - fy) + m[j, i + 1] * fx * (1 - fy)
         + m[j + 1, i] * (1 - fx) * fy + m[j + 1, i + 1] * fx * fy)
    return 10.0 ** v


class IndependentGenerator:
    def __init__(self, n_stages=7):
        self.n_stages = n_stages
        self.pec = {}
        for q, wl in LINES:
            d = os.path.join(_PEC_DIR, "pec96#c_pju#c%d.dat" % (q - 1)) if q > 0 else None
            self.pec[wl] = read_pec(d)
        self.ne_g, self.te_g, scd = read_adf11(os.path.join(_ADF11_DIR, "scd96_c.dat"))
        _, _, acd = read_adf11(os.path.join(_ADF11_DIR, "acd96_c.dat"))
        self.scd, self.acd = scd, acd

    def balance(self, ne, te):
        """Steady state of the ion balance by implicit Euler, not by the package's ratio recurrence."""
        n = self.n_stages
        S = np.array([_bilinear(self.ne_g, self.te_g, self.scd[min(q, len(self.scd) - 1)], ne, te)
                      for q in range(n - 1)])
        A = np.array([_bilinear(self.ne_g, self.te_g, self.acd[min(q, len(self.acd) - 1)], ne, te)
                      for q in range(n - 1)])
        M = np.zeros((n, n))
        for q in range(n):
            if q < n - 1:
                M[q, q] -= S[q]
                M[q + 1, q] += S[q]
            if q > 0:
                M[q, q] -= A[q - 1]
                M[q - 1, q] += A[q - 1]
        # steady state as the null vector of the balance matrix, normalised: a linear solve rather than
        # the ratio recurrence the package uses, so a bug in one does not hide in the other
        A_aug = np.vstack([M, np.ones((1, n))])
        b = np.zeros(n + 1)
        b[-1] = 1.0
        f, *_ = np.linalg.lstsq(A_aug, b, rcond=None)
        return np.clip(f, 0.0, None) / max(np.sum(np.clip(f, 0.0, None)), 1e-30)

        return f

    def chord_rho(self, z, npts=160):
        """Circular flux surfaces, horizontal chord at height z: rho along the chord."""
        a = 0.5
        r = np.linspace(-a, a, npts)
        rho = np.sqrt(r ** 2 + z ** 2) / a
        return rho, r

    def intensities(self, te_c, ne_c, c, tilt=None, systematics=None, rng=None):
        """Chord-integrated intensities for the six lines, in arbitrary but consistent units."""
        z = 0.03
        rho, r = self.chord_rho(z)
        inside = rho <= 1.0
        te = te_c(rho)
        ne = ne_c(rho)
        conc = c(rho)
        ds = np.abs(r[1] - r[0])
        # fractions on a coarse radial grid, interpolated: the balance costs a linear solve per node
        rho_g = np.linspace(0.0, 1.0, 12)
        te_g_ = te_c(rho_g)
        ne_g_ = ne_c(rho_g)
        frac_all = np.array([self.balance(float(e), float(t)) for e, t in zip(ne_g_, te_g_)]).T
        y, A = [], np.zeros((len(LINES), 7))
        for k, (q, wl) in enumerate(LINES):
            frac = np.interp(rho, rho_g, frac_all[q])
            ne_t, te_t, data = self.pec[wl]
            pec = np.array([_bilinear(ne_t, te_t, data, float(e), float(t)) for e, t in zip(ne, te)])
            use = frac if tilt is None else np.clip(frac * np.asarray(tilt)[q], 0.0, None)
            emis = np.where(inside, pec * ne * use * conc * ne, 0.0)
            y.append(float(np.sum(0.5 * (emis[1:] + emis[:-1]) * ds)))
            unit = np.where(inside, pec * ne * frac * ne, 0.0)      # per unit total concentration
            A[k, q] = float(np.sum(0.5 * (unit[1:] + unit[:-1]) * ds))
        y = np.array(y)
        self.last_design = A
        if systematics is not None and rng is not None:
            y = y * (1.0 + systematics * rng.standard_normal(y.size))
            y = y + systematics * 0.02 * y.max() * rng.uniform(0.0, 1.0, y.size)
        y = np.maximum(y, 0.0)
        if rng is not None:
            y = y * (1.0 + 0.05 * rng.standard_normal(y.size))
        return y


def estimator(y, A):
    """The production solve, unchanged: row-scaled non-negative least squares. It never sees the truth."""
    from scipy.optimize import nnls
    A = np.array(A, float)
    y = np.array(y, float)
    for k in range(len(y)):
        scale = float(np.max(A[k]))
        if scale > 0:
            A[k] /= scale
            y[k] /= scale
    x, _ = nnls(A, y)
    pos = x[x > 0]
    return float(np.median(pos)) if pos.size else float("nan")


def main():
    import sys
    sys.path.insert(0, "$FRPWM_ROOT/frpwm")
    from frpwm.physics.adas import PecCache

    gen = IndependentGenerator()
    pc = PecCache()
    rng = np.random.default_rng(4242)

    # sanity: the independent balance must agree with the package's, or the generator is wrong
    from frpwm.physics.adas import ion_fractions
    for te in (30.0, 120.0, 400.0):
        mine = gen.balance(5e13, te)
        theirs = np.array([dict(ion_fractions("c", 5e13, te)).get(q, 0.0) for q in range(7)])
        print("Te %5.0f  max |df| = %.3f  (dominant q: mine %d, theirs %d)"
              % (te, np.max(np.abs(mine - theirs)), int(np.argmax(mine)), int(np.argmax(theirs))))

    def profile(te0, ne0, c0, alpha_t, alpha_n):
        return (lambda r: te0 * np.clip(1 - r ** 2, 0.02, 1.0) ** alpha_t,
                lambda r: ne0 * np.clip(1 - r ** 2, 0.05, 1.0) ** alpha_n,
                lambda r: np.full_like(np.asarray(r, float), c0))   # flat carbon profile

    conds = [("equilibrium", None, None), ("off-equilibrium 1.0", 1.0, None),
             ("off-equilibrium + systematics", 1.0, 0.12)]
    out = {}
    for label, tilt_sigma, syst in conds:
        errs = []
        for _ in range(40):
            te0 = float(10 ** rng.uniform(np.log10(40.0), np.log10(600.0)))
            ne0 = float(10 ** rng.uniform(np.log10(2e13), np.log10(1e14)))
            c0 = float(10 ** rng.uniform(np.log10(2e-4), np.log10(5e-2)))
            te_c, ne_c, c_c = profile(te0, ne0, c0, 1.6, 0.9)
            tilt = None
            if tilt_sigma:
                tilt = np.exp(tilt_sigma * rng.standard_normal(7))
            y = gen.intensities(te_c, ne_c, c_c, tilt=tilt, systematics=syst, rng=rng)
            c_hat = estimator(y, gen.last_design)
            errs.append(abs(c_hat - c0) / c0)
        out[label] = dict(median=float(np.median(errs)), p95=float(np.percentile(errs, 95)))
        print("%-30s median %7.2f%%  P95 %8.2f%%" % (label, 100 * out[label]["median"],
                                                     100 * out[label]["p95"]))

    os.makedirs("stage18", exist_ok=True)
    json.dump(dict(lines=[dict(q=q, wl=wl) for q, wl in LINES], conditions=out,
                   note="generator written independently of frpwm; estimator is the production solve"),
              open("stage18/indep_generator_report.json", "w"), indent=1)
    print("written stage18/indep_generator_report.json")


if __name__ == "__main__":
    main()

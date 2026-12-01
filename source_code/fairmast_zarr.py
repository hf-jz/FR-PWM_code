"""Convert FAIR-MAST shots into the group layout `frpwm.data.mast.load_shot` expects.

Layout written: summary/{time, ip, line_average_n_e} and equilibrium/{time, beta_normal}, which are the
keys of mast.SIGNALS. Values keep their store units (A, m^-3, dimensionless); the current is
interpolated onto the Thomson time base so the plant reads a single clock.
"""
import os
import sys

import fsspec
import numpy as np
import zarr

BASE = "https://s3.echo.stfc.ac.uk/mast/level1/shots/%s.zarr"
OUTDIR = "/tmp/mast28"


def convert(shot, outdir=OUTDIR):
    src = zarr.open(fsspec.filesystem("http").get_mapper(BASE % shot), mode="r")
    t_ne = np.asarray(src["ayc/time"][...], float)
    ne = np.asarray(src["ayc/ne_core"][...], float)
    te_core = np.asarray(src["ayc/te_core"][...], float)
    t_efm = np.asarray(src["efm/all_times"][...], float)
    ip = np.asarray(src["efm/plasma_current_c"][...], float)
    betan = np.asarray(src["efm/betan"][...], float)

    mag = np.nanmax(np.abs(ip))
    if not (1e4 <= mag <= 5e6):
        raise RuntimeError("plasma current %.3g A outside the plausible band; wrong array" % mag)

    okn = np.isfinite(t_ne) & np.isfinite(ne)
    oki = np.isfinite(t_efm) & np.isfinite(ip)
    okb = np.isfinite(t_efm) & np.isfinite(betan)
    ip_on_ne = np.interp(t_ne, t_efm[oki], ip[oki], left=np.nan, right=np.nan)
    ok = okn & np.isfinite(ip_on_ne)
    if ok.sum() < 20:
        raise RuntimeError("only %d frames after alignment" % int(ok.sum()))

    out = os.path.join(outdir, "%s.zarr" % shot)
    z = zarr.open(out, mode="w")
    s = z.create_group("summary")
    s["time"] = t_ne[ok]
    s["ip"] = ip_on_ne[ok]
    s["line_average_n_e"] = ne[ok]
    s["te_core"] = te_core[ok]
    e = z.create_group("equilibrium")
    e["time"] = t_efm[okb]
    e["beta_normal"] = betan[okb]
    return dict(shot=shot, path=out, n_frames=int(ok.sum()),
                t=[round(float(t_ne[ok][0]), 4), round(float(t_ne[ok][-1]), 4)],
                ne=[float(np.nanmin(ne[ok])), float(np.nanmax(ne[ok]))],
                ip=[float(np.nanmin(ip_on_ne[ok])), float(np.nanmax(ip_on_ne[ok]))])


if __name__ == "__main__":
    os.makedirs(OUTDIR, exist_ok=True)
    for s in (sys.argv[1:] or ["28315"]):
        try:
            print(convert(s))
        except Exception as exc:  # noqa: BLE001
            print(s, "FAILED", type(exc).__name__, exc)

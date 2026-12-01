"""Which transitions does the local ADAS mirror actually carry, per carbon charge state?

If a state has no line, the state vector can never reach full rank, and the total concentration can only
be identifiable if the ones vector happens to lie in the row space of the lines that do exist.
"""
import os
import sys

sys.path.insert(0, "$FRPWM_ROOT/2015年10月25日安装STRAHL软件备份完整资料和攻略/plasma_spec2conc")
import adas_pec                                        # noqa: E402

ADAS = "$FRPWM_ROOT/2015年10月25日安装STRAHL软件备份完整资料和攻略/adas_full/adf15"
d = os.path.join(ADAS, "pec96#c")

for fn in sorted(os.listdir(d)):
    if "pju" not in fn:
        continue
    stage = int(fn.split("#c")[-1].split(".")[0])
    q = stage + 1                       # ADAS counts the ionising stage; C VI, not C V
    wls = []
    for wl, ne, te, pec in adas_pec.iter_blocks(os.path.join(d, fn)):
        wls.append(float(wl))
    wls = sorted(set(round(w, 1) for w in wls))
    print("q=%d  %-24s %2d transitions  %s" % (q, fn, len(wls), wls[:8]))

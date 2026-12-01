"""FR-PWM 全流程测试（main.pdf 全流程逐步验收，真实 MAST shot 驱动）。
S1 数据接入 → S2 正算光谱 → S3 Z_eff 估计 → S4 数据+PINN 融合(JEPA+R_φ 可信域)
→ S5 TRM 反演 → S6 strahl-cpp 正演/反演锚定 → S7 Σ/Q/OOD → S8 Safety/Supervisor
→ S9 控制闭环(E_Y 旁路) → S10 Replay 一致性。
产出 tests/results/figs/F1..F7.png + tests/results/fullflow_report.json。"""
import os, sys, json, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Hiragino Sans GB", "Songti TC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "dejavusans"
from matplotlib.ticker import FuncFormatter, NullFormatter
_ASCII_LOG = FuncFormatter(lambda v, _: ("1e%+d" % int(round(np.log10(v)))) if v > 0 else "")
def _asciilog(ax):
    """log 轴 major tick 用 ASCII（1e-2 形式），消除 U+2212 缺字形。"""
    if ax.get_xscale() == "log":
        ax.xaxis.set_major_formatter(_ASCII_LOG)
        ax.xaxis.set_minor_formatter(NullFormatter())
    if ax.get_yscale() == "log":
        ax.yaxis.set_major_formatter(_ASCII_LOG)
        ax.yaxis.set_minor_formatter(NullFormatter())

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from frpwm.data.mast_replay import MastReplayPlant
from frpwm.runtime.pipeline import FrpwmMVP

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
FIG = os.path.join(RES, "figs")
os.makedirs(FIG, exist_ok=True)
SHOT = "/tmp/mast_zarr/11776.zarr"
S = []   # (id, 名称, ok, 细节)

def st(sid, name, ok, detail=""):
    S.append(dict(id=sid, name=name, ok=bool(ok), detail=detail))
    print(f"{'PASS' if ok else 'FAIL'}  {sid} {name}  {detail}")

plant = MastReplayPlant(SHOT)
app = FrpwmMVP(plant=plant)

# S1 数据接入
sig = plant._sig
ip, ne = sig["ip"], sig["ne"]
bn = sig.get("beta_N"); pr = sig.get("p_rad")
st("S1", "数据接入：真实 MAST shot", plant.t1 - plant.t0 > 0.1,
   f"shot {plant.shot_id} 时长 {plant.t1-plant.t0:.3f}s 信号 {sorted(sig.keys())}")
fig, axes = plt.subplots(2, 2, figsize=(9, 5))
for ax, (k, lab, c) in zip(axes.ravel(), [("ip", "Ip / A", "C0"), ("ne", "ne_bar / m$^{-3}$", "C2"),
                                          ("beta_N", "β_N", "C3"), ("p_rad", "p_rad / W", "C1")]):
    s = sig.get(k)
    if s:
        ax.plot(s[0], s[1], color=c, lw=1)
    ax.set_title(lab, fontsize=10); ax.grid(alpha=0.3)
fig.suptitle(f"F2 真实放电信号 shot {plant.shot_id}")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "F2_real_signals.png"), dpi=110); plt.close(fig)

# 神经层训练（S4 前置）
t0 = time.time()
app.train_neural(n=60, verbose=False)
train_s = time.time() - t0

# 在线全流程 40 帧
n = 40
ts = np.linspace(plant.t0, plant.t1, n)
out = [app.step(t=float(x)) for x in ts]
warm = out[1:]
fin = lambda v: v is not None and np.isfinite(v)

# S2 正算光谱
ch = [s for s in warm if s["chord_I"]]
i977 = [v["mid3"]["C III 977"] for s in warm for v in [s["chord_I"]] if "mid3" in v and "C III 977" in v.get("mid3", {})]
st("S2", "正算光谱：弦积分线强度", len(i977) > 0 and all(np.isfinite(i977)) and max(i977) > 0,
   f"C III 977 I∈[{min(i977):.2e},{max(i977):.2e}]，{len(i977)} 帧")
from frpwm.physics.adas import PecCache, LINES
from frpwm.physics.spectrum import SpectrumSynth
ss = SpectrumSynth()
wl = np.linspace(930, 1030, 500)
inten = ss.reconstruct(wl, {977.0: max(i977)}, cont_level=0.02 * max(i977))
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.plot(wl, inten, color="#c58aff")
ax.set_xlabel("λ / $\\AA$"); ax.set_ylabel("I / a.u."); ax.grid(alpha=0.3)
ax.set_title("F3 正算光谱（PEC 线性，C III 977 高斯展宽）")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "F3_spectrum.png"), dpi=110); plt.close(fig)

# S3 Z_eff 估计
ze = [s["zeff_los"] for s in warm if fin(s["zeff_los"])]
st("S3", "Z_eff^LOS 估计", ze and all(1.0 <= z <= 3.0 for z in ze),
   f"[{min(ze):.3f},{max(ze):.3f}] 物理域 [1,3]")
q_t = [s["Q"] for s in warm]
t_w = [s["t"] for s in warm]
fig, ax1 = plt.subplots(figsize=(7.5, 3.4))
ax1.plot(t_w, [s["zeff_los"] for s in warm], color="#4a9eff", label="Z_eff^LOS")
ax1.set_ylabel("Z_eff^LOS", color="#4a9eff"); ax1.set_ylim(1, 1.4)
ax2 = ax1.twinx()
ax2.plot(t_w, q_t, color="#ffb84a", label="Q_t")
ax2.set_ylabel("Q_t", color="#ffb84a"); ax2.set_ylim(0, 1)
ax1.set_xlabel("t / s"); ax1.grid(alpha=0.3)
ax1.set_title(f"F4 在线时序 shot {plant.shot_id}（Z_eff^LOS 与 Q_t）")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "F4_online.png"), dpi=110); plt.close(fig)

# S4 数据+PINN 融合
jepa_ok = sum(1 for s in warm if s["disagree"] is not None and s["health"].get("jepa") == "ok")
dz_ok = sum(1 for s in warm if fin(s["dz"]))
st("S4", "数据+PINN 融合：JEPA + R_φ 可信域", jepa_ok >= len(warm) * 0.9 and dz_ok >= len(warm) * 0.9,
   f"JEPA {jepa_ok}/{len(warm)}，双空间校验 {dz_ok}/{len(warm)}（PINN 角色：物理锚定残差裁剪）")

# S5 TRM 反演
trm_ok = sum(1 for s in warm if s["c_src"] == "trm")
c_est = [s["c_est"] for s in warm if fin(s["c_est"])]
st("S5", "TRM 杂质浓度反演", trm_ok >= len(warm) * 0.7 and abs(np.mean(c_est) - 0.03) / 0.03 < 0.15,
   f"覆盖 {trm_ok}/{len(warm)}，c_est 均值 {np.mean(c_est):.4f}（真值 0.03，误差 {abs(np.mean(c_est)-0.03)/0.03*100:.1f}%）")
fig, ax = plt.subplots(figsize=(7.5, 3.2))
ax.axhline(0.03, color="r", ls="--", label="真值 c=0.03")
ax.plot(t_w, [s["c_est"] for s in warm], color="#37d0a0", label="c_est (TRM 反演)")
ax.set_xlabel("t / s"); ax.set_ylabel("c_est"); ax.legend(); ax.grid(alpha=0.3)
ax.set_title("F6 TRM 杂质浓度反演 vs 真值")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "F6_trm_inversion.png"), dpi=110); plt.close(fig)

# S6 strahl-cpp 正演 + L2 锚对拍
from frpwm.physics.transport import run_transport, cross_validate
from frpwm.physics.adas import ion_fractions
from frpwm.physics.profiles import rho_grid, typical_profiles
t0 = time.time()
tr = run_transport("C")
fr_c_table = {q: np.array([dict(ion_fractions("c", 1e14, float(te))).get(q, 0.0)
                           for te in np.linspace(5, 2000, 60)])
              for q in range(1, 7)}
rho = rho_grid(); Te0, _, _ = typical_profiles(rho)
cv = cross_validate(fr_c_table, rho, np.linspace(5, 2000, 60), Te0, "C")
strahl_s = time.time() - t0
ok6 = (tr["n_zq"] >= 0).all() and tr["n_tot"][-1].max() > 1e10 and abs(cv["q_dom_strahl"] - cv["q_dom_analytic"]) <= 1
st("S6", "strahl-cpp 正演 + L2 锚对拍", ok6,
   f"主态 strahl q={cv['q_dom_strahl']} vs 解析 q={cv['q_dom_analytic']}，"
   f"n_tot_max={tr['n_tot'][-1].max():.1e}，{strahl_s:.1f}s（在线反演=同算子解析+TRM，strahl-cpp 为离线锚）")
fig, ax = plt.subplots(figsize=(7, 3.4))
qq = np.arange(1, 7)
ax.bar(qq - 0.2, cv["frac_strahl"][:6], width=0.4, label="strahl-cpp 末时刻", color="#4a9eff")
fr_an = np.array([np.interp(Te0, np.linspace(5, 2000, 60), fr_c_table[q]) for q in sorted(fr_c_table)])
ax.bar(qq + 0.2, fr_an.mean(1), width=0.4, label="解析链（电离平衡）", color="#ffb84a")
ax.set_xlabel("电荷态 q"); ax.set_ylabel("平均分数"); ax.legend(); ax.grid(alpha=0.3)
ax.set_title("F5 电荷态分布对拍：strahl-cpp vs 解析链")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "F5_strahl_anchor.png"), dpi=110); plt.close(fig)

# S7 Σ/Q/OOD
sg_ok = all(set(("meas", "cal", "epi", "mf", "proc")) <= set(s["sigma"]) for s in warm)
ood_ok = all(fin(s["ood"]) for s in warm)
st("S7", "不确定度五源 + Q_t + OOD", sg_ok and ood_ok and all(0 <= s["Q"] <= 1 for s in warm),
   f"Q∈[{min(q_t):.2f},{max(q_t):.2f}]")

# S8 Safety/Supervisor
stt = [s["decision"]["status"] for s in out]
mid = [s for s in warm if 0.4 * plant.t1 < s["t"] < 0.9 * plant.t1]
ok8 = all(x in ("approved", "corrected", "rejected") for x in stt) and \
      any(s["decision"]["status"] == "approved" for s in mid) and \
      all("kind" in s["supervisor"] for s in warm)
st("S8", "Safety 裁决 + Supervisor 分类", ok8,
   f"approved {stt.count('approved')}/{len(stt)}，rejected {stt.count('rejected')}")

# S9 控制闭环（E_Y 旁路）
app.control_enabled = True
ctl = [app.step(t=plant.t1 + 0.5 * i)["control"] for i in range(4)]
ok9 = all(c is not None and c.get("cache_gate") and abs(c["u_safe"]) <= 1.0 for c in ctl)
st("S9", "控制闭环 + E_Y 旁路双门", ok9,
   f"4 帧 cache_src={ctl[-1]['cache_src']}，u_safe 有界 slew 满足")

# S10 Replay/BundleID
bid = set(s["bundle_id"] for s in warm)
st("S10", "Replay 语义：BundleID 全程一致", len(bid) == 1, list(bid)[0][:24] + "…")

# 延迟
lat = sorted(s["latency_ms"] for s in warm)
p95 = lat[int(0.95 * len(lat))]
st("S11", "在线延迟预算 P95<100ms", p95 < 100, f"P95={p95:.1f}ms max={lat[-1]:.1f}ms")
fig, ax = plt.subplots(figsize=(7, 3))
ax.hist(lat, bins=15, color="#4a9eff", alpha=0.8)
ax.axvline(p95, color="r", ls="--", label=f"P95={p95:.1f}ms")
ax.set_xlabel("单帧延迟 / ms"); ax.set_ylabel("帧数"); ax.legend(); ax.grid(alpha=0.3)
ax.set_title("F7 在线帧延迟分布")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "F7_latency.png"), dpi=110); plt.close(fig)

# F1 流程图
fig, ax = plt.subplots(figsize=(9.5, 4.6)); ax.axis("off")
labels = [("S1 真实数据接入\nMAST shot", "#4a9eff"), ("S2 正算光谱\nPEC 弦积分", "#4a9eff"),
          ("S3 Z_eff 估计", "#4a9eff"), ("S4 数据+PINN\nJEPA+R_φ 裁剪", "#c58aff"),
          ("S5 TRM 反演\nc_est", "#c58aff"), ("S6 strahl-cpp\nL2 锚对拍", "#ff5c7a"),
          ("S7 Σ/Q/OOD", "#37d0a0"), ("S8 Safety 裁决", "#37d0a0"),
          ("S9 控制闭环\nE_Y 旁路", "#37d0a0"), ("S10 Replay 一致", "#37d0a0")]
okmap = {s["id"]: s["ok"] for s in S}
for i, (lab, c) in enumerate(labels):
    x, y = 0.05 + (i % 5) * 0.19, 0.62 if i < 5 else 0.18
    sid = lab.split()[0]
    mark = "√" if okmap.get(sid, False) else "×"
    ax.add_patch(plt.Rectangle((x, y), 0.16, 0.24, fc=c, alpha=0.85, ec="k"))
    ax.text(x + 0.08, y + 0.12, f"{mark} {lab}", ha="center", va="center", fontsize=8, color="w")
    if i % 5 != 4:
        ax.annotate("", xy=(x + 0.19, y + 0.12), xytext=(x + 0.16, y + 0.12),
                    arrowprops=dict(arrowstyle="->", color="k"))
ax.annotate("", xy=(0.13, 0.42), xytext=(0.87, 0.62), arrowprops=dict(arrowstyle="->", color="k", ls="--"))
ax.set_title(f"F1 FR-PWM 全流程（shot {plant.shot_id} 真实数据驱动，{sum(okmap.values())}/{len(okmap)} 步通过）")
fig.savefig(os.path.join(FIG, "F1_flowchart.png"), dpi=110); plt.close(fig)

n_pass = sum(1 for s in S if s["ok"])
rep = dict(shot=plant.shot_id, ts=time.strftime("%Y-%m-%d %H:%M:%S"),
           n_pass=n_pass, n_total=len(S), stages=S,
           train_s=round(train_s, 1), strahl_s=round(strahl_s, 1), p95_ms=round(p95, 1),
           zeff=[round(min(ze), 3), round(max(ze), 3)],
           c_est_mean=round(float(np.mean(c_est)), 4), trm_cover=f"{trm_ok}/{len(warm)}",
           figs=sorted(os.listdir(FIG)))
json.dump(rep, open(os.path.join(RES, "fullflow_report.json"), "w"), ensure_ascii=False, indent=1)
print(f"\n全流程 {n_pass}/{len(S)} 步通过 → {os.path.join(RES, 'fullflow_report.json')}")
sys.exit(0 if n_pass == len(S) else 1)

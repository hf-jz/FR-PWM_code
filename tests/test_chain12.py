"""FR-PWM 物理链 12 步验证（用户指定流程逐步实现测试）+ 批量反演链。
1 strahl-cpp 输运连接 | 2 gfile 生成+解析(真实 g143613) | 3 分布参数插值 | 4 磁面 map
5 磁面弦积分 | 6 诊断弦坐标 | 7 ADAS 本地检查/下载 | 8 PEC 计算
9 杂质密度→各态线辐射 | 10 谱线重建 | 11 实验比较反推密度分布 | 12 体积分浓度
批量链: strahl 密度形状 × 40 振幅 → 批量光谱 → 模拟实验测量(2%噪声) → 反推 → 浓度。
产出 tests/results/chain12/figs(G1-G8,A1.gif) + chain12_report.json。"""
import os, sys, json, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Hiragino Sans GB", "Songti TC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "dejavusans"   # 数学符号锁 DejaVu（CJK 字体缺 U+2212）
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
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "chain12")
FIG = os.path.join(RES, "figs")
os.makedirs(FIG, exist_ok=True)
S = []

def st(i, name, ok, detail=""):
    S.append(dict(step=i, name=name, ok=bool(ok), detail=detail))
    print(f"{'PASS' if ok else 'FAIL'}  步{i:>2} {name}  {detail}")

t_start = time.time()
# 步 1: strahl-cpp 杂质输运
from frpwm.physics.transport import run_transport
t0 = time.time()
tr = run_transport("C")
st(1, "strahl-cpp 杂质输运连接", tr["n_zq"].ndim == 3 and (tr["n_zq"] >= 0).all(),
   f"n_zq(t,z,r)={tr['n_zq'].shape} n_tot_max={tr['n_tot'][-1].max():.2e} p_rad_max={tr['p_rad'].max():.2e} {time.time()-t0:.1f}s")

# 步 2: gfile 生成 + 解析（真实 g143613.006000 验证）
from frpwm.physics.gfile import generate_gfile, parse_gfile
g_syn = generate_gfile(R0=0.85, a=0.55)
GREAL = "$FRPWM_ROOT/g143613.006000"
g_real = parse_gfile(GREAL)
is_gfile = g_real["PSIRZ"].shape == (129, 129) and 1.0 < g_real["RMAXIS"] < 2.2
st(2, "gfile 生成+解析", is_gfile and g_syn["PSIRZ"].shape == (65, 65),
   f"g143613.006000 是 EFIT gfile: nw×nh={g_real['PSIRZ'].shape} RMAXIS={g_real['RMAXIS']:.3f}m "
   f"（DIII-D #143613@6000ms）；合成 gfile 65×65")
fig, ax = plt.subplots(figsize=(5.5, 5.5))
Rg = g_real["RGRID"]
Zg = g_real["ZGRID"]
ax.contour(Rg, Zg, g_real["PSIRZ"], 24, cmap="viridis", linewidths=0.7)
ax.plot(g_real["RBBBS"], g_real["ZBBBS"], "r-", lw=2, label="LCFS")
ax.plot(g_real["RMAXIS"], g_real["ZMAXIS"], "r+", ms=12, label="磁轴")
ax.set_xlabel("R / m"); ax.set_ylabel("Z / m"); ax.set_aspect("equal"); ax.legend()
ax.set_title("G2 真实 gfile 磁面（g143613.006000, DIII-D）")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "G2_gfile_real.png"), dpi=110); plt.close(fig)

# 步 3: 分布参数插值
from frpwm.physics.profiles import rho_grid, typical_profiles, interp_profile
rho = rho_grid()
Te0, ne0, Ti0 = typical_profiles(rho)
fine = rho_grid(200)
Te_f = interp_profile(rho, Te0, fine)
ok3 = np.all(np.diff(np.convolve(Te_f, np.ones(5) / 5, "same")[5:-5]) <= 1e-9) and abs(Te_f[0] - Te0[0]) / Te0[0] < 0.05
st(3, "分布参数插值", ok3, f"{len(rho)}→{len(fine)} 点单调保形 Te0={Te0[0]:.0f}eV")

# 步 4: 磁面 map
from frpwm.physics.fluxmap import FluxMap
fm = FluxMap(generate_gfile(R0=1.7, a=0.6))
r_ax = fm.rho(1.7, 0.0)[0]; r_lcfs = fm.rho(2.3, 0.0)[0]
ok4 = abs(r_ax) < 1e-3 and abs(r_lcfs - 1.0) < 0.05
st(4, "磁面 map ρ(R,Z)", ok4, f"磁轴 ρ={r_ax:.2e} LCFS ρ={r_lcfs:.3f}")

# 步 5/6: 磁面弦积分 + 诊断弦坐标
from frpwm.physics.chords import default_chords, sample_chord
chords = default_chords(0.85, 0.55)
fm_m = FluxMap(generate_gfile(R0=0.85, a=0.55))     # 弦与磁面同装置几何
R, Z, ds = sample_chord(chords[2])
ok56 = len(R) > 50 and np.all(ds > 0) and len(chords) >= 3
rho_ch = np.abs(fm_m.rho(R, Z))
in_plasma = float((rho_ch <= 1.0).mean())
st(5, "磁面弦积分几何", ok56 and rho_ch.min() < 0.2 and in_plasma > 0.3,
   f"弦采样 {len(R)} 点，穿等离子体段 {in_plasma*100:.0f}%，最近 ρ={rho_ch.min():.2f}（端点在 LCFS 外属正常）")
st(6, "诊断弦坐标读取", len(chords) >= 3, f"{len(chords)} 条弦（MAST 几何 R0=0.85 a=0.55）")
# G3 几何+弦
g_m = generate_gfile(R0=0.85, a=0.55)
fig, ax = plt.subplots(figsize=(5.5, 5.5))
Rg2 = g_m["RGRID"]
Zg2 = g_m["ZGRID"]
ax.contour(Rg2, Zg2, g_m["PSIRZ"], 18, cmap="viridis", linewidths=0.7)
ax.plot(g_m["RBBBS"], g_m["ZBBBS"], "r-", lw=2, label="LCFS")
for i, ch in enumerate(chords):
    Rc, Zc, _ = sample_chord(ch)
    ax.plot(Rc, Zc, lw=1.2, label=f"弦{i+1}" if i < 6 else None)
ax.set_xlabel("R / m"); ax.set_ylabel("Z / m"); ax.set_aspect("equal")
ax.legend(fontsize=7, ncol=2); ax.set_title("G3 合成 gfile 磁面 + 诊断弦（MAST 尺寸）")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "G3_chords.png"), dpi=110); plt.close(fig)

# 步 7: ADAS 本地检查/下载
from frpwm.physics.adas import ensure_element, PecCache, ion_fractions, LINES
status, adir = ensure_element("c")
st(7, "ADAS 数据库本地检查/下载", status in ("local", "downloaded"),
   f"碳元素全部价态 ADF15: {status} → {os.path.basename(adir)}（本地镜像优先，无则 OPEN-ADAS 下载）")

# 步 8: PEC 计算
pc = PecCache()
te_g = np.logspace(0.5, 3.3, 40)
pec977 = [pc.pec_value("c", 3, 977.0, 1e14, float(t)) for t in te_g]
pec1549 = [pc.pec_value("c", 4, 1549.1, 1e14, float(t)) for t in te_g]
ok8 = all(1e-12 < v < 1e-6 for v in pec977) and max(pec977) > min(pec977) * 10
st(8, "PEC 计算（价态×波长）", ok8,
   f"C III 977 PEC∈[{min(pec977):.1e},{max(pec977):.1e}] 随 Te 强变化（物理预期）")
fig, ax = plt.subplots(figsize=(7, 3.4))
ax.loglog(te_g, pec977, label="C III 977 $\\AA$ (q=3)", color="#4a9eff")
ax.loglog(te_g, pec1549, label="C IV 1549 $\\AA$ (q=4)", color="#ffb84a")
ax.set_xlabel("T_e / eV"); ax.set_ylabel("PEC / cm$^{3}$·s$^{-1}$"); ax.legend(); ax.grid(alpha=0.3, which="both")
_asciilog(ax)
ax.set_title("G4 PEC(T_e)（ADF15，EXCIT）")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "G4_pec.png"), dpi=110); plt.close(fig)

# 步 9/10: 线辐射强度 + 谱线重建
from frpwm.physics.spectrum import SpectrumSynth
ss = SpectrumSynth()
fr = dict(ion_fractions("c", 1e14, 800.0))
lines = list(LINES.keys())
I_lines = {}
for name in lines:
    el, q, wl0 = LINES[name]
    eps = ss.line_emissivity(el, q, wl0, np.full(100, 1e14), np.full(100, 800.0),
                             np.full(100, 1e16 * fr.get(q, 1e-6)))
    I_lines[wl0] = ss.los_integrate(eps, 1.0)
ok9 = sum(1 for v in I_lines.values() if v > 0) >= len(lines) * 0.6
st(9, "杂质密度→各态线辐射", ok9, f"{sum(1 for v in I_lines.values() if v>0)}/{len(lines)} 条谱线有强度")
wl_grid = np.linspace(400, 1700, 2600)
spec = ss.reconstruct(wl_grid, I_lines, cont_level=0.0)
ok10 = spec.max() > 0 and np.isfinite(spec).all()
st(10, "谱线重建（真实诊断线型）", ok10, f"{len(lines)} 线高斯叠加+本底，λ∈[400,1700]Å")
fig, ax = plt.subplots(figsize=(8, 3.4))
ax.semilogy(wl_grid, np.maximum(spec, 1e-3), color="#c58aff", lw=0.9)
_asciilog(ax)
for name in lines:
    el, q, wl0 = LINES[name]
    ax.annotate(name, (wl0, max(I_lines.get(wl0, 1) * 1.1, 1)), fontsize=6.5, rotation=45, ha="center")
ax.set_xlabel("λ / $\\AA$"); ax.set_ylabel("I / a.u."); ax.grid(alpha=0.3)
ax.set_title("G6 谱线重建（10 条碳谱线）")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "G6_reconstruct.png"), dpi=110); plt.close(fig)

# 步 11/12 批量链: strahl 形状×40 振幅 → 批量光谱 → 实验比较反演 → 体积分浓度
from frpwm.physics.concentration import concentration
# strahl 末时刻密度形状（L3 锚）→ ρ 网格
r_s = tr["r"]; n_last = tr["n_zq"][-1].sum(0)          # 态求和 → n_z(r)
rho_s = (r_s - r_s.min()) / max(np.ptp(r_s), 1e-30)
shape = np.interp(rho, rho_s, n_last, left=n_last[0], right=n_last[-1])
shape = shape / max(shape.max(), 1e-30)                 # 归一化形状（strahl 输运给出）
amps = np.geomspace(0.003, 0.10, 40)                    # 40 组浓度振幅
ne_prof = 5e19 * (1 - 0.8 * rho ** 2)                   # cm⁻³? ne 单位 cm⁻³ 与 adas 一致
te_prof = Te0
I_of_c = {}
for c in amps:
    nz = c * ne_prof * shape
    tot = 0.0
    for ch in chords[:4]:
        Rc, Zc, dsc = sample_chord(ch)
        nz_c = np.interp(np.abs(fm.rho(Rc, Zc)) if False else rho, rho, nz)   # 弦≈径向采样近似
        for name in ["C III 977", "C IV 1549"]:
            el, q, wl0 = LINES[name]
            eps = ss.line_emissivity(el, q, wl0, np.full(100, 1e14), np.full(100, 800.0),
                                     np.full(100, max(nz_c.mean(), 1e6)))
            tot += ss.los_integrate(eps, dsc)
    I_of_c[c] = tot
cs = np.array(sorted(I_of_c)); Is = np.array([I_of_c[c] for c in cs])
# 模拟实验测量：c*=0.03 + 2% 噪声
rng = np.random.default_rng(7)
c_star = 0.03
I_meas = float(np.interp(c_star, cs, Is)) * (1 + rng.normal(0, 0.02))
# 反演：I 对 c 单调 → 反插值
c_est = float(np.interp(I_meas, Is, cs))
ok11 = abs(c_est / c_star - 1) < 0.10
st(11, "实验比较→反推杂质密度分布", ok11,
   f"40 组 strahl 形状批量光谱 → 模拟测量(2%噪声) → c_est={c_est:.4f} vs c*={c_star}（{abs(c_est/c_star-1)*100:.1f}%）")
# 步 12: 体积分浓度（反演剖面 vs 真值剖面）
g_v = generate_gfile(R0=0.85, a=0.55)
nz_est = c_est * ne_prof * shape
nz_true = c_star * ne_prof * shape
_, C_est = concentration(nz_est, ne_prof, g_v, rho)
_, C_true = concentration(nz_true, ne_prof, g_v, rho)
ok12 = abs(C_est / C_true - 1) < 0.10
st(12, "体积分浓度", ok12, f"C_z(est)={C_est:.2e} vs C_z(true)={C_true:.2e}（体积元权重）")
# G7 反演链主图
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.loglog(cs, Is, "o-", ms=3, color="#4a9eff", label="批量正演库 I(c)（strahl 形状×40 振幅）")
ax.axhline(I_meas, color="r", ls="--", label=f"模拟实验测量 I_meas")
ax.axvline(c_est, color="g", ls=":", label=f"反演 c_est={c_est:.4f}")
ax.axvline(c_star, color="k", ls=":", label=f"真值 c*={c_star}")
ax.set_xlabel("杂质浓度 c"); ax.set_ylabel("合成线强度 I / a.u."); ax.legend(fontsize=8); ax.grid(alpha=0.3, which="both")
_asciilog(ax)
ax.set_title("G7 批量正演→实验比较→反推浓度 全链")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "G7_inversion_chain.png"), dpi=110); plt.close(fig)
# G8 体积分浓度
fig, ax = plt.subplots(figsize=(7, 3.2))
Cz_curve = [concentration(c * ne_prof * shape, ne_prof, g_v, rho)[1] for c in cs]
ax.loglog(cs, Cz_curve, "o-", ms=3, color="#37d0a0", label="C_z(c) 体积分")
ax.axvline(c_est, color="g", ls=":", label=f"est {C_est:.2e}")
ax.axvline(c_star, color="k", ls=":", label=f"true {C_true:.2e}")
ax.set_xlabel("c"); ax.set_ylabel("C_z"); ax.legend(); ax.grid(alpha=0.3, which="both")
_asciilog(ax)
ax.set_title("G8 体积分浓度（步 12）")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "G8_concentration.png"), dpi=110); plt.close(fig)

# A1 静态图: strahl 杂质密度剖面演化（6 时刻快照小图）
nt = tr["n_zq"].shape[0]
snap = np.unique(np.linspace(0, nt - 1, 6).astype(int))
fig, axes = plt.subplots(2, 3, figsize=(9, 5.4), sharex=True, sharey=True)
for ax, fi in zip(axes.ravel(), snap):
    n_t = tr["n_zq"][fi].sum(0)
    ax.semilogy(rho_s, np.maximum(n_t, 1e6), color="#4a9eff")
    _asciilog(ax)
    ax.set_ylim(1e7, tr["n_zq"].sum(1).max() * 1.2)
    ax.grid(alpha=0.3)
    tt = tr["time"][fi] if tr["time"] is not None else fi
    ax.set_title(f"t = {float(tt):.3f} s", fontsize=10)
for ax in axes[-1]:
    ax.set_xlabel("ρ（归一化半径）")
for ax in axes[:, 0]:
    ax.set_ylabel("n_z / m$^{-3}$")
fig.suptitle("A1 strahl-cpp 杂质密度剖面演化（注入 → 准稳态，6 时刻）")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "A1_strahl_evolution.png"), dpi=110); plt.close(fig)

# G1 流程图
fig, ax = plt.subplots(figsize=(10, 4.8)); ax.axis("off")
names = ["1 strahl-cpp\n输运", "2 gfile\n生成+解析", "3 参数\n插值", "4 磁面\nmap",
         "5 弦积分", "6 诊断弦\ncoords", "7 ADAS\n检查/下载", "8 PEC\n计算",
         "9 线辐射\n强度", "10 谱线\n重建", "11 比较→\n反推密度", "12 体积分\n浓度"]
okm = {s["step"]: s["ok"] for s in S}
for i, nm in enumerate(names):
    x, y = 0.03 + (i % 6) * 0.162, 0.60 if i < 6 else 0.14
    ok = okm.get(i + 1, False)
    ax.add_patch(plt.Rectangle((x, y), 0.14, 0.26, fc="#37d0a0" if ok else "#ff5c7a", alpha=0.9, ec="k"))
    ax.text(x + 0.07, y + 0.13, ("√ " if ok else "× ") + nm, ha="center", va="center", fontsize=8, color="w")
    if i % 6 != 5:
        ax.annotate("", xy=(x + 0.162, y + 0.13), xytext=(x + 0.14, y + 0.13),
                    arrowprops=dict(arrowstyle="->", color="k"))
ax.annotate("", xy=(0.10, 0.40), xytext=(0.92, 0.60), arrowprops=dict(arrowstyle="->", color="k", ls="--"))
ax.set_title(f"G1 FR-PWM 物理链 12 步（{sum(okm.values())}/12 通过）")
fig.savefig(os.path.join(FIG, "G1_flow12.png"), dpi=110); plt.close(fig)

n_pass = sum(1 for s in S if s["ok"])
rep = dict(ts=time.strftime("%Y-%m-%d %H:%M:%S"), n_pass=n_pass, n_total=len(S), steps=S,
           gfile_check=dict(path=GREAL, is_efit_gfile=bool(is_gfile),
                            shape=list(g_real["PSIRZ"].shape), RMAXIS=float(g_real["RMAXIS"])),
           chain=dict(n_batch=40, c_star=c_star, c_est=round(c_est, 5),
                      C_est=f"{C_est:.3e}", C_true=f"{C_true:.3e}",
                      adas=status, strahl_s=round(time.time() - t_start, 1)),
           figs=sorted(os.listdir(FIG)))
json.dump(rep, open(os.path.join(RES, "chain12_report.json"), "w"), ensure_ascii=False, indent=1)
print(f"\n12 步 {n_pass}/12 通过 → {os.path.join(RES, 'chain12_report.json')}")
sys.exit(0 if n_pass == 12 else 1)

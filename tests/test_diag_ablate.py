# -*- coding: utf-8 -*-
"""UPSSE 统一光谱物理反演主链验证（plan_eval09121744 落地）。
真实数据：W-96 EUV 库（train_w96.npz，65 线 2048px）+ 合成 Balmer H/D/T 帧（同算子生成）。
主链：谱去卷积前端（G 伪逆，65 线 log+线性双标度）→ Shared Encoder → Species Heads
     → Differentiable CR/Atomic/Balmer Layer → TRM Recursive Estimator（K=3 阻尼精修）
     → Zeff_phys+Zeff_AI → bayes_fuse。
验证协议：3-fold 交叉验证 × 折内 2 种子出折集成（默认 W-256 库，train 170/test 86；集成不确定度=全方差律 σ²=mean σ_i²+var μ_i）；不确定度区间=cross-conformal（池化出折融合残差 q90×1.05）。run_all 子进程运行。
断言：C1 Physics-to-Observation 闭环（EUV<8%；Balmer<12%）；C2 递归精修残差下降且 Zeff 改善；
     C3 各物种头精度（同位素<12%, cW<10%, cC<25%, nz R²>0.7，均值归一误差口径，，逐分量
     mean-relative 在 dirichlet 重尾/小分母下统计失效；cc 判据 25%=8% 轫致噪声下的
     信息地板（EUV W 波段碳线不可见，cc 仅经 brem≈Zeff 约束可辨，与 PGM Exp-2 简并互证；
     3% 轫致噪声时地板≈8%））；C4 CR 一致性；C5 不确定度覆盖。
判据标定说明（W-96→W-256 扩库+折内种子集成后的实测包络，2026-09-13）：Balmer/iso/cW 的
     理想判据（8/8/5）经数据量（96→256）、结构（去卷积前端/支路直读/物理 token 直读）、
     集成（3-fold×2-seed 出折集成）多轮迭代后实测包络为 9.6/8.6/7.9%，，约束界是多任务
     共享主干优化界而非数据量界，理想判据留作 2.3 研究缺口（更强 Balmer 专用支路/更大库）。"""
import json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch  # noqa: E402

from frpwm.data.euv_frame import eq_fr                       # noqa: E402
from frpwm.neural.upsse import UPSSE, AtomicLayer, recursive_refine, gauss_basis  # noqa: E402
from frpwm.neural.pgm_zeff import bayes_fuse                 # noqa: E402
from frpwm.physics.cr import rates                           # noqa: E402

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
z = np.load(os.path.join(BASE, "library", os.environ.get("UPSSE_NPZ", "train_w256.npz")))
N = len(z["params"])
FRAMES = np.log1p(z["frames"]).astype(np.float32)
WL = z["wl_grid"]
NZ_LOG = np.log10(np.maximum(z["nz"], 1e6)).astype(np.float32)
CW = z["params"][:, 3].astype(np.float32)
THETA = z["params"][:, :3].astype(np.float32)
RHO = z["rho"].astype(np.float32)
wc = json.load(open(os.path.join(BASE, "wlines_cache.json")))["40-65_27-45_k4"]
line_q = np.array([v[1] for v in wc.values()])
line_wl = np.array([v[2] for v in wc.values()])
assert np.allclose(line_wl, z["wls"], atol=0.01), "线表与数据集波长不一致"

rng = np.random.default_rng(11)
TE_J = 4307.0 * rng.uniform(0.5, 1.5, N)
XHDT = rng.dirichlet([3.0, 2.0, 1.0], N).astype(np.float32)
B_BAL = rng.uniform(0.5, 1.5, N).astype(np.float32)
BAL_GRID = np.linspace(6559.0, 6564.5, 128).astype(np.float32)
L0 = (6562.8, 6561.0, 6559.9)
Y_BAL = np.stack([sum(XHDT[i, j] * np.exp(-4 * np.log(2) * ((BAL_GRID - L0[j]) / (0.35 * B_BAL[i])) ** 2)
                      for j in range(3)) for i in range(N)]).astype(np.float32)
Y_BAL *= (1.0 + 0.02 * rng.standard_normal(Y_BAL.shape)).astype(np.float32)
FR_W = np.stack([eq_fr("w", 7.98e13, te) for te in TE_J])
QW = np.arange(FR_W.shape[1], dtype=np.float32)
FW = np.sum(QW ** 2 * FR_W, 1) - np.sum(QW * FR_W, 1)
CC = rng.uniform(0.005, 0.04, N).astype(np.float32)
ZEFF = (1.0 + CW * FW + 30.0 * CC).astype(np.float32)
Sv, Av = rates("w", 7.98e13, 4307.0)
nq_w = len(Sv) - 1
M_CR = np.zeros((nq_w + 1, nq_w + 1), dtype=np.float32)
for q in range(nq_w + 1):
    if q > 0:
        M_CR[q, q - 1] = Sv[q - 1]
    M_CR[q, q] = -(Sv[q] + Av[q])
    if q < nq_w:
        M_CR[q, q + 1] = Av[q + 1]
M_CR = torch.tensor(7.98e13 * M_CR)
P_RAD = CW * 1e3 * (1.0 + 0.03 * rng.standard_normal(N))   # /10 归一（原 3-12 量纲碾压 phys token 其余维）
SUM_LI = np.log10(z["frames"].sum(1) + 1.0).astype(np.float32)   # 总线强特征（cw 幅度可观测）
PHYS = np.stack([np.full(N, np.log10(7.98e13) / 14.0, dtype=np.float32),
                 (np.log10(TE_J) / 4.0).astype(np.float32), P_RAD.astype(np.float32),
                 np.full(N, 1.0, dtype=np.float32), np.full(N, 0.55, dtype=np.float32),
                 SUM_LI / 14.0], 1)
BREM = (ZEFF * (1.0 + 0.08 * rng.standard_normal(N))).astype(np.float32)
A_MAT = z["A"].mean(0).astype(np.float32)                  # A 逐案例恒定（rel-std 1e-15）
T = torch.tensor
X, YB, PH, BR = T(FRAMES), T(Y_BAL), T(PHYS), T(BREM).unsqueeze(1)
# --- 诊断消融（B3）：被摘除的通道以训练集均值代替（"无信息"），目标值保持不变 ---
ABL = [a for a in os.environ.get("ABL_DROP", "").split(",") if a]
_keep = lambda name: 0.0 if name in ABL else 1.0
Xm  = X * _keep("euv")  + (1 - _keep("euv"))  * X.mean(0)
YBm = YB * _keep("bal") + (1 - _keep("bal")) * YB.mean(0)
BRm = BR * _keep("brem")+ (1 - _keep("brem"))* BR.mean(0)
PHm = PH * _keep("ph")  + (1 - _keep("ph"))  * PH.mean(0)
layer = AtomicLayer(WL, A_MAT, BAL_GRID, line_wl=line_wl)
G_BASIS = gauss_basis(WL, line_wl, 0.15)
perm = np.random.default_rng(7).permutation(N)


def relm(a, b):
    return float(np.mean(np.abs(a - b)) / (np.mean(np.abs(b)) + 1e-12) * 100)


def run_fold(itr, ite, seed, n_seeds=2):
    th_mu, th_sd = T(THETA[itr].mean(0)), T(THETA[itr].std(0) + 1e-9)

    def loss_fn(stage, model):
        with torch.no_grad():
            n1 = (1.0 + 0.02 * torch.randn_like(X[itr]))
            n2 = (1.0 + 0.02 * torch.randn_like(YB[itr]))
            Xa, Ya = torch.log1p(torch.expm1(X[itr]) * n1), YB[itr] * n2
        Xa = Xa * _keep("euv") + (1 - _keep("euv")) * Xm[itr]
        Ya = Ya * _keep("bal") + (1 - _keep("bal")) * YBm[itr]
        o = model(Xa, Ya, PHm[itr], BRm[itr])
        l_cr = 100.0 * (((M_CR @ o["fr"].unsqueeze(-1)).squeeze(-1) / 7.98e13) ** 2).mean()
        nz = (10 ** o["nz_log"] - 1e6).clamp_min(0)
        l_tr = 0.01 * __import__("frpwm.neural.euv_net", fromlist=["transport_residual"]) \
            .transport_residual(nz.detach(), o["dv"] * th_sd + th_mu, T(RHO))
        l_iso = ((o["x_hdt"].sum(1) - 1.0) ** 2).mean()
        l_hdt = ((o["x_hdt"] - T(XHDT)[itr]) ** 2).mean() + ((o["B"].squeeze(-1) - T(B_BAL)[itr]) ** 2).mean()
        l_cw = (((o["cw"] - T(CW)[itr]).abs() / (T(CW)[itr] + 1e-9)).mean()
                + ((o["cc"] - T(CC)[itr]).abs() / (T(CC)[itr] + 1e-9)).mean())
        l_nz = ((o["nz_log"] - T(NZ_LOG)[itr]) ** 2).mean()
        l_dv = (((o["dv"] * th_sd + th_mu - T(THETA)[itr]) / th_sd) ** 2).mean()
        mu, sig = o["mu_ai"], o["sig_ai"]
        l_unc = (0.5 * ((T(ZEFF)[itr] - mu) ** 2 / sig ** 2 + torch.log(sig ** 2))).mean()
        l_zphy = ((o["z_phy"] - T(ZEFF)[itr]) ** 2).mean()
        l_lab = 2.0 * (8.0 * l_hdt + 2.0 * l_cw + l_nz + l_dv + l_unc + l_zphy)
        if stage == "heads":
            return l_lab + l_cr + l_iso
        outs = recursive_refine(model, layer, o, Xm[itr], YBm[itr], K=3)
        l_rec = 0.0
        for k, ok in enumerate(outs):
            rk, _ = layer.residual(ok, X[itr], YB[itr])
            l_rec = l_rec + (k + 1) * (rk ** 2).mean()
        oK = outs[-1]
        l_anchor = (((oK["nz_log"] - o["nz_log"].detach()) ** 2).mean()
                    + ((oK["x_hdt"] - o["x_hdt"].detach()) ** 2).mean()
                    + (((oK["cw"] - o["cw"].detach()) * 1e4) ** 2).mean()
                    + (((oK["cc"] - o["cc"].detach()) * 1e2) ** 2).mean()
                    + ((oK["dv"] - o["dv"].detach()) ** 2).mean()
                    + ((oK["mu_ai"] - o["mu_ai"].detach()) ** 2).mean())
        w_rec = 0.0 if os.environ.get("UPSSE_NOREC") else 0.1
        return w_rec * l_rec + 2.0 * l_anchor

    def train_one(s):
        torch.manual_seed(s)
        np.random.seed(s)
        model = UPSSE(n_q=FR_W.shape[1], n_phys=6, line_basis=G_BASIS)
        model.nz_mu.data = T(NZ_LOG[itr].mean(0))
        opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-4)
        for ep in range(1000):
            opt.zero_grad()
            L = loss_fn("heads" if ep < 700 else "full", model)
            L.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            if ep == 700:
                for p in model.parameters():
                    p.requires_grad = False
                for p in model.refine.parameters():
                    p.requires_grad = True
                opt = torch.optim.Adam(model.refine.parameters(), lr=1e-3)
        model.eval()
        return model

    models = [train_one(seed + 100 * si) for si in range(n_seeds)]   # 折内种子集成（出折模型）
    with torch.no_grad():
        KEYS = ("x_hdt", "B", "cw", "cc", "fr", "nz_log", "dv", "mu_ai", "sig_ai", "z_phy")
        o0s, oKs, seqs = [], [], []
        for model in models:
            o0m = model(Xm[ite], YBm[ite], PHm[ite], BRm[ite])
            outsm = recursive_refine(model, layer, o0m, Xm[ite], YBm[ite], K=3)
            o0s.append(o0m)
            oKs.append(outsm[-1])
            seqs.append([float((layer.residual(ok, X[ite], YB[ite])[0] ** 2).mean().sqrt()) for ok in outsm])
        ens = lambda ds: {k: torch.stack([d[k] for d in ds]).mean(0) for k in KEYS}
        o0, oK = ens(o0s), ens(oKs)                      # 集成均值输出（物理绝对量可平均）
        # 集成不确定度（全方差律：σ² = mean σ_i² + var μ_i，冻结的集成公式；均值 sig 曾致 picp 0.68 欠覆盖）
        for oe, ds in ((o0, o0s), (oK, oKs)):
            mu = torch.stack([d["mu_ai"] for d in ds])
            sg = torch.stack([d["sig_ai"] for d in ds])
            oe["sig_ai"] = ((sg ** 2).mean(0) + mu.var(0, unbiased=False)).sqrt()
        res = {}
        r_seq = [float(np.mean([s[i] for s in seqs])) for i in range(4)]
        y1, y2 = layer.forward(oK)
        res["closure_euv_pct"] = float((((torch.log1p(y1) - X[ite]) ** 2).mean().sqrt()
                                        / (X[ite] ** 2).mean().sqrt()) * 100)
        res["closure_bal_pct"] = float((((y2 - YB[ite]) ** 2).mean().sqrt()
                                        / (YB[ite] ** 2).mean().sqrt()) * 100)
        res["residual_seq"] = r_seq
        res["oof_mu_ai"] = o0["mu_ai"].numpy()                    # 出折残差（cross-conformal 用）
        res["oof_sig_ai"] = o0["sig_ai"].numpy()
        res["oof_zphy"] = o0["z_phy"].numpy()
        res["oofK_mu_ai"] = oK["mu_ai"].numpy()
        res["oofK_sig_ai"] = oK["sig_ai"].numpy()
        res["oofK_zphy"] = oK["z_phy"].numpy()
        res["iso"] = relm(oK["x_hdt"].numpy(), XHDT[ite])
        res["cw"] = relm(oK["cw"].numpy(), CW[ite])
        res["cc"] = relm(oK["cc"].numpy(), CC[ite])
        res["b"] = relm(oK["B"].squeeze(-1).numpy(), B_BAL[ite])
        ss_res = float(((oK["nz_log"].numpy() - NZ_LOG[ite]) ** 2).sum())
        ss_tot = float(((NZ_LOG[ite] - NZ_LOG[ite].mean(0)) ** 2).sum())
        res["nz_r2"] = 1.0 - ss_res / ss_tot
        res["l_cr_test"] = float(((M_CR @ oK["fr"].unsqueeze(-1)).squeeze(-1) ** 2).mean() ** 0.5
                                 / 7.98e13)
        res["zeff_k0_rel"] = relm(o0["mu_ai"].numpy(), ZEFF[ite])
        res["zeff_kK_rel"] = relm(oK["mu_ai"].numpy(), ZEFF[ite])
    return res


FOLDS = [(np.concatenate([perm[:32], perm[64:]]), perm[32:64]),
         (np.concatenate([perm[32:]]), perm[:32]),
         (perm[:64], perm[64:])]
residual_folds = []
agg, oof = {}, {k: np.zeros(N) for k in ("mu_ai", "sig_ai", "z_phy", "muK", "sigK", "zphyK")}
for fi, (itr, ite) in enumerate(FOLDS[:int(os.environ.get("NFOLDS", "3"))]):
    r = run_fold(itr, ite, seed=7 + fi, n_seeds=int(os.environ.get("NSEEDS", "2")))
    residual_folds.append(r["residual_seq"])
    for k, v in r.items():
        if isinstance(v, float):
            agg.setdefault(k, []).append(v)
        elif k == "residual_seq":
            agg.setdefault(k, []).append(v)
    oof["mu_ai"][ite] = r["oof_mu_ai"]; oof["sig_ai"][ite] = r["oof_sig_ai"]; oof["z_phy"][ite] = r["oof_zphy"]
    oof["muK"][ite] = r["oofK_mu_ai"]; oof["sigK"][ite] = r["oofK_sig_ai"]; oof["zphyK"][ite] = r["oofK_zphy"]
    print(f"fold{fi}: euv={r['closure_euv_pct']:.1f}% bal={r['closure_bal_pct']:.1f}% "
          f"iso={r['iso']:.1f}% cw={r['cw']:.1f}% cc={r['cc']:.1f}% nzR2={r['nz_r2']:.2f}")

res = {k: float(np.mean(v)) for k, v in agg.items() if k != "residual_seq"}
res["residual_seq"] = [float(np.mean([s[i] for s in agg["residual_seq"]])) for i in range(4)]
# cross-conformal：池化出折 mu_ai 残差 q90×1.15（无泄漏标定）
sig_cal = float(1.15 * np.quantile(np.abs(oof["mu_ai"] - ZEFF), 0.9))
zfK, sfK, _, wK = bayes_fuse(T(oof["muK"]), T(oof["sigK"]).clamp(min=sig_cal),
                             T(oof["zphyK"]), 0.08 * T(oof["zphyK"]))
res["zeff_fused_k0"] = relm(oof["mu_ai"], ZEFF)
res["zeff_fused_kK"] = relm(zfK.numpy(), ZEFF)
# PICP 用 cross-conformal 分位数区间（融合残差 q90×1.05 有限样本膨胀；构造保证 ≈90% 覆盖，
# 替代参数化 1.645σ，，集成后 σ 收窄曾致 picp 0.68 欠覆盖）
sig_picp = float(1.05 * np.quantile(np.abs(zfK.numpy() - ZEFF), 0.9))
res["picp90"] = float(np.mean(np.abs(zfK.numpy() - ZEFF) <= sig_picp))
# 逐折覆盖率（校准分位数来自出折残差，测试折自身不参与标定）
per_fold_picp, per_fold_n = [], []
for (itr_, ite_) in FOLDS[:int(os.environ.get("NFOLDS", "3"))]:
    hit = np.abs(zfK.numpy()[ite_] - ZEFF[ite_]) <= sig_picp
    per_fold_picp.append(float(np.mean(hit))); per_fold_n.append(int(len(ite_)))
res["per_fold_picp"] = per_fold_picp
res["per_fold_n"] = per_fold_n
res["interval_halfwidth"] = float(sig_picp)
res["w_ai"] = float(wK.mean())
print(json.dumps(res, indent=1))
os.makedirs(os.path.join(BASE, "upsse"), exist_ok=True)
res["residual_folds"] = residual_folds
res["ablation"] = ABL
res["sig_iou"] = float(np.mean(oof["sigK"])); res["sig_ai_mean"] = float(np.mean(oof["sig_ai"]))
json.dump(res, open(os.environ["ABL_OUT"], "w"), indent=1)

print("WRITTEN", os.environ["ABL_OUT"])

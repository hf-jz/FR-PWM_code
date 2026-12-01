"""真实 shot 全流程演示巡检（tokamark-v1 → FR-PWM 全功能点验证）。
每炮：神经层训练(炮时基) → 全模块在线 40 帧 → 14 项功能点检查 → 问题实录。
产出 results/demo_mast_report.json（演示页/答辩用证据）。"""
import os, sys, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from frpwm.data.mast_replay import MastReplayPlant
from frpwm.runtime.pipeline import FrpwmMVP

SHOT_POOLS = ["/tmp/mast_zarr", "/tmp/mast_zarr_b30"]

def pick_shots(k=6):
    """按时长/ip 峰值多样性选 k 炮。"""
    cands = []
    for pool in SHOT_POOLS:
        if not os.path.isdir(pool):
            continue
        for d in sorted(os.listdir(pool)):
            if d.endswith(".zarr"):
                cands.append(os.path.join(pool, d))
    infos = []
    for zp in cands:
        try:
            p = MastReplayPlant(zp)
            ip_max = float(np.max(np.abs(p._sig["ip"][1]))) if "ip" in p._sig else 0
            infos.append((zp, p.t1 - p.t0, ip_max))
        except Exception as e:  # noqa: BLE001
            infos.append((zp, 0.0, 0.0))
    infos = [x for x in infos if x[1] > 0.1]
    infos.sort(key=lambda x: x[2])
    if len(infos) <= k:
        return [x[0] for x in infos]
    idx = np.linspace(0, len(infos) - 1, k).astype(int)
    return [infos[i][0] for i in idx]

def check_shot(zpath, n_train=60, n_online=40):
    """单炮全流程 → (功能点 dict, 问题 list, 指标 dict)。"""
    plant = MastReplayPlant(zpath)
    app = FrpwmMVP(plant=plant)
    t0 = time.time()
    app.train_neural(n=n_train)
    out = [app.step(t=float(x)) for x in np.linspace(plant.t0, plant.t1, n_online)]
    warm = out[1:]                                   # 去冷启动帧
    P, M = [], {}
    last = out[-1]
    sid = plant.shot_id
    def pt(name, ok, detail=""):
        P.append((name, bool(ok), detail))
    fin = lambda v: v is not None and np.isfinite(v)
    pt("数据织物 fabric", last["health"].get("fabric") == "ok")
    pt("12步物理链", all(s["health"].get("physics_chain") == "ok" for s in warm),
       f"c_est∈[{min(s['c_est'] for s in warm if s['c_est']):.4f},"
       f"{max(s['c_est'] for s in warm if s['c_est']):.4f}]")
    ze = [s["zeff_los"] for s in warm if fin(s["zeff_los"])]
    pt("Z_eff^LOS 物理合理", ze and all(1.0 <= z <= 3.0 for z in ze), f"[{min(ze):.2f},{max(ze):.2f}]")
    jepa_ok = sum(1 for s in warm if s["disagree"] is not None and s["health"].get("jepa") == "ok")
    pt("JEPA 在线融合", jepa_ok >= len(warm) * 0.9, f"{jepa_ok}/{len(warm)}")
    ood_ok = all(fin(s["ood"]) for s in warm)
    pt("OOD 评分有限", ood_ok)
    reg_ok = sum(1 for s in warm if s["regime"] and all(0 <= v <= 1 for v in s["regime"].values()))
    pt("HRM regime 概率域", reg_ok >= len(warm) * 0.9, f"{reg_ok}/{len(warm)}")
    trm_ok = sum(1 for s in warm if s["c_src"] == "trm")
    pt("TRM 反演覆盖", trm_ok >= len(warm) * 0.7, f"{trm_ok}/{len(warm)}")
    dz_ok = sum(1 for s in warm if fin(s["dz"]))
    pt("世界模型双空间校验", dz_ok >= len(warm) * 0.9, f"{dz_ok}/{len(warm)}")
    rk_ok = all(all(0 <= r["P"] <= 1 and r["tte"] >= 0 for r in s["risks"]) for s in warm)
    pt("风险事件良构", rk_ok)
    st_ok = all(s["decision"]["status"] in ("approved", "corrected", "rejected") for s in out)
    mid = [s for s in warm if 0.4 * plant.t1 < s["t"] < 0.9 * plant.t1]
    pt("Safety 语义", st_ok and (not mid or any(s["decision"]["status"] == "approved" for s in mid)),
       f"approved {sum(1 for s in warm if s['decision']['status']=='approved')}/{len(warm)}")
    pt("Supervisor 分类", all("kind" in s["supervisor"] for s in warm))
    q_ok = all(0.0 <= s["Q"] <= 1.0 for s in warm)
    pt("Q_t 有界", q_ok, f"[{min(s['Q'] for s in warm):.2f},{max(s['Q'] for s in warm):.2f}]")
    sg_ok = all(set(("meas", "cal", "epi", "mf", "proc")) <= set(s["sigma"]) for s in warm)
    al_ok = all(s["aligned"] is None or s["aligned"]["t_slow_src"] <= s["t"] + 1e-12 for s in warm)
    pt("Σ五源+对齐不变量", sg_ok and al_ok)
    lat = sorted(s["latency_ms"] for s in warm)
    p95 = lat[int(0.95 * len(lat))]
    pt("在线预算 P95<100ms", p95 < 100, f"P95={p95:.1f}ms max={lat[-1]:.1f}ms")
    bid = set(s["bundle_id"] for s in warm)
    pt("BundleID 全程一致", len(bid) == 1)
    # 问题实录
    probs = []
    for name, ok, detail in P:
        if not ok:
            probs.append(f"shot {sid}: {name} FAIL {detail}")
    for s in warm:
        for m, h in s["health"].items():
            if h != "ok" and f"{m}:{h}" not in " ".join(probs):
                probs.append(f"shot {sid} t={s['t']:.3f}: 模块 {m} -> {h}")
    M = dict(shot=sid, duration=round(plant.t1 - plant.t0, 3),
             zeff=[round(min(ze), 3), round(max(ze), 3)] if ze else None,
             Q=[round(min(s["Q"] for s in warm), 3), round(max(s["Q"] for s in warm), 3)],
             trm_cover=f"{trm_ok}/{len(warm)}", p95_ms=round(p95, 1),
             approved=sum(1 for s in warm if s["decision"]["status"] == "approved"),
             rejected=sum(1 for s in warm if s["decision"]["status"] == "rejected"),
             train_s=round(time.time() - t0, 1))
    return P, probs, M

def run(k=6):
    shots = pick_shots(k)
    print(f"演示巡检 {len(shots)} 炮: {[os.path.basename(s) for s in shots]}")
    all_P, all_probs, all_M = [], [], []
    for zp in shots:
        t0 = time.time()
        P, probs, M = check_shot(zp)
        ok_n = sum(1 for _, ok, _ in P if ok)
        print(f"  shot {M['shot']}: 功能点 {ok_n}/{len(P)} 过, 问题 {len(probs)} 条, "
              f"Z_eff={M['zeff']}, TRM={M['trm_cover']}, P95={M['p95_ms']}ms ({time.time()-t0:.0f}s)")
        all_P += [(M["shot"],) + p for p in P]
        all_probs += probs
        all_M.append(M)
    rep = dict(n_shots=len(shots), n_checks=len(all_P),
               n_pass=sum(1 for p in all_P if p[2]), problems=all_probs, shots=all_M,
               ts=time.strftime("%Y-%m-%d %H:%M:%S"))
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "demo_mast_report.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(rep, open(out, "w"), ensure_ascii=False, indent=1)
    print(f"\n功能点 {rep['n_pass']}/{rep['n_checks']} 过, 问题 {len(all_probs)} 条 → {out}")
    for p in all_probs[:10]:
        print("  !", p)
    return rep

if __name__ == "__main__":
    run()

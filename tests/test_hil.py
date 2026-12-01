"""HIL 闭环台架（P2-15，报告 18 章：数字孪生 + PCS + AI + Safety 闭环，统计 jitter/稳定性/回退）。
2000 步闭环（合成植物 @1kHz 语义），含故障注入窗口，验证闭环稳定+降级正确。"""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def run_hil(steps=2000, dt=0.001, inject_at=1000):
    from frpwm.runtime.pipeline import FrpwmMVP
    from frpwm.app.pcs import PcsEmulator
    from frpwm.runtime.latency import LatencyLedger
    app = FrpwmMVP()
    pcs = PcsEmulator()
    led = LatencyLedger()
    stat = dict(steps=0, interlock=0, rejects=0, stale_frames=0, faults=0,
                max_abs_u=0.0, degraded=0)
    fid = 0
    t0 = time.perf_counter()
    for i in range(steps):
        fid += 1
        if i == inject_at:
            app.pc.pec = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("HIL gpu fault"))
        if i == inject_at + 50:
            app.pc.pec = app.pc.__class__().pec.__wrapped__ if hasattr(app.pc.pec, "__wrapped__") else app.pc.pec
        s = led.tick("jepa", lambda: app.step(t=20.0 * i / steps))
        stat["steps"] += 1
        if "fault" in str(s["health"].get("physics_chain", "")):
            stat["faults"] += 1
        if s["degrade"] > 0:
            stat["degraded"] += 1
        pcs.heartbeat()
        if pcs.watchdog():
            stat["interlock"] += 1
        u, ok = pcs.apply({"heat": (s["control"] or {}).get("u_safe", 0.0)}, frame_id=fid)
        if not ok:
            stat["rejects"] += 1
        stat["max_abs_u"] = max(stat["max_abs_u"], abs(u["heat"]))
    stat["wall_ms"] = (time.perf_counter() - t0) * 1000
    stat["avg_step_ms"] = stat["wall_ms"] / steps
    lat = led.report()
    return stat, lat

if __name__ == "__main__":
    stat, lat = run_hil(2000)
    assert stat["faults"] >= 49, stat                     # 注入窗口内持续回退
    assert stat["max_abs_u"] <= 1.0 + 1e-9                # 量程约束
    assert lat["jepa"]["P99"] < 10.0, lat["jepa"]         # P99<10ms 预算
    assert stat["interlock"] == 0 and stat["rejects"] == 0
    print(f"HIL OK: {stat['steps']} 步, 故障回退帧 {stat['faults']}, "
          f"P99={lat['jepa']['P99']:.2f}ms, WCET={lat['jepa']['WCET']:.2f}ms, avg={stat['avg_step_ms']:.2f}ms")

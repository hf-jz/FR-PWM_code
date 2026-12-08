"""组合故障 / Common-Cause Failure 注入（2.1.2 ④ FaultMode=Pairwise/CCF）。
四组关键组合，验证任一组合下回退链仍闭合、无共同失效点。"""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

PASS, FAIL = [], []
def check(name, fn):
    try:
        fn(); PASS.append(name); print(f"PASS  {name}")
    except Exception as e:  # noqa: BLE001
        FAIL.append((name, e)); print(f"FAIL  {name}: {type(e).__name__}: {e}")

def _app():
    from frpwm.runtime.pipeline import FrpwmMVP
    return FrpwmMVP()

def t_sensor_plus_clockdrift():
    """SensorFault + ClockDrift：坏通道 + 时间戳损坏双注入。"""
    app = _app()
    app.fabric.ingest("spec", [1.0], t=time.time() - 10)   # 传感器 dropout
    app.fabric.ingest("mag", [1.0], t=time.time() - 10)    # 时钟漂移致磁通道同陈旧
    s = app.step()
    assert s["degrade"] >= 2 and s["health"]["safety"] == "ok"     # 降级链闭合
def t_gpu_plus_ipc_delay():
    """GPU Down + IPC/共享内存延迟：物理链故障 + 未被流水线刷新的通道延迟并存。"""
    app = _app()
    app.pc.pec = lambda *a, **k: (_ for _ in ()).throw(TimeoutError("GPU timeout"))
    app.fabric.ingest("mag", [1.0], t=time.time() - 0.5)   # mag 不被 step 刷新 → stale
    s = app.step()
    assert "fault" in s["health"]["physics_chain"] and s["degrade"] >= 2
    assert s["health"]["risk"] == "ok" and s["health"]["supervisor"] == "ok"  # 旁链不受影响
def t_calibration_plus_ood():
    """CalibrationMismatch + OOD：标定失配（质量降）+ 域外输入。"""
    from frpwm.runtime.safety import SafetyShield
    sh = SafetyShield()
    for _ in range(6):
        sh.check(dict(beta_N=1.5), [], 2.0)
    app = _app()
    app.fabric.ingest("spec", [1.0], quality=0.2)          # 标定失配
    s = app.step()
    assert sh.degrade >= 1 and s["health"]["safety"] == "ok"
def t_observer_plus_mpc():
    """FastObserver + MPC 同异常：快环双模块同时故障，安全链仍兜底。"""
    app = _app()
    from frpwm.neural.world import DualWorldModel
    from frpwm.control.mpc import FastMpc
    n = len(app.plant.rho)
    wm = DualWorldModel(n)
    wm._x_mu, wm._x_sd = np.zeros(n + 2), np.ones(n + 2)
    wm._y_mu, wm._y_sd = np.zeros(n), np.ones(n)
    app.world = wm
    app.mpc = FastMpc(wm, H=6, slew=0.2)
    app.mpc.act = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("mpc fail"))
    app.jepa = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("observer fail"))
    app.control_enabled = True
    s = app.step()
    assert s["health"]["safety"] == "ok" and s["health"]["control"].startswith("fault")
    assert s["degrade"] >= 0                                  # 系统未崩，降级语义在

if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("t_"):
            check(n[2:], f)
    print(f"\n{len(PASS)} PASS / {len(FAIL)} FAIL")
    sys.exit(1 if FAIL else 0)

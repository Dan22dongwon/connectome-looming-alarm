"""D448 D - 진단 집계 (reports/d448/diag_main.json + 저장 기록 → reports/d448/diag_summary.json). 등록 docs/d448_plan.md 그대로."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import f4_v3_plan as vp   # noqa: E402

DT = vp.POLICY_DT_S
C2 = 0.38831


def cp(k, n):
    return [0.0 if k == 0 else float(beta.ppf(.025, k, n - k + 1)), 1.0 if k == n else float(beta.ppf(.975, k + 1, n - k))]


def upper1(k, n):
    return 1.0 if k == n else float(beta.ppf(.95, k + 1, n - k))


def main():
    d = json.loads((ROOT / "reports/d448/diag_main.json").read_text())
    flight = float(d["flight_s"])
    out = {"wall_s_note": "runs/d448/main.log 벽시계 261 s", "reset_check": d["reset_check"], "gate_contact": d["gate"],
           "provenance": d["provenance"], "arms": {}}
    for arm in ("TTC_d321", "G0"):
        rr = np.load(ROOT / f"data/derived/d448_main/resetcheck_{arm}_ep0.npz")
        ra = rr["alarm"] > 0.5
        reset_alarms = [{"env": int(e), "t_s": round((int(np.argmax(ra[:, e])) + 1) * DT, 3),
                         "score": float(rr["score"][int(np.argmax(ra[:, e])), e])} for e in np.flatnonzero(ra.any(0))]
        b = [b for b in d["blocks"] if b["name"] == f"gf_{arm}_0.15"][0]
        plan = {}
        for r in b["episodes"]:
            for e, p in enumerate(r["plan"]):
                if p:
                    plan[e] = p
        nulls, balls = [], []
        for r in b["episodes"]:
            z = np.load(ROOT / r["file"])
            a = z["alarm"] > 0.5
            for e in range(a.shape[1]):
                k = int(np.argmax(a[:, e])) if a[:, e].any() else None
                if r["episode_records"]["has_ball"][e]:
                    rec = {key: z[key][:, e] for key in ("alarm", "side", "cmd_vy", "root_pos", "root_quat", "ball_uvz", "hit")}
                    ev = vp.episode_events(rec, launch_step=int(plan[e]["launch_step"]), flight_s=flight)
                    balls.append({"ep": r["ep"], "env": e, "lead_s": ev["lead_s"], "pre_launch": bool(ev["pre_launch_alarm"]),
                                  "t_alarm_s": ev["t_alarm_s"], "hit": bool(r["episode_records"]["hit"][e])})
                else:
                    nulls.append({"ep": r["ep"], "env": e, "t_s": None if k is None else round((k + 1) * DT, 3),
                                  "score": None if k is None else float(z["score"][k, e]),
                                  "counts_k-3..k": None if k is None else [round(float(x), 5) for x in z["score"][max(0, k - 3):k + 1, e]]})
        fa = [x for x in nulls if x["t_s"] is not None]
        leads = [x["lead_s"] for x in balls if x["lead_s"] is not None and not x["pre_launch"]]
        out["arms"][arm] = {
            "null_fa": len(fa), "null_n": len(nulls), "null_fa_cp95": cp(len(fa), len(nulls)),
            "null_fa_upper1_95": upper1(len(fa), len(nulls)), "null_alarms": fa,
            "null_fa_0_1s": sum(x["t_s"] <= 1.0 for x in fa), "null_fa_1_6s": sum(x["t_s"] > 1.0 for x in fa),
            "reset_check_alarms": reset_alarms,
            "ball_alarmed": sum(x["t_alarm_s"] is not None for x in balls), "ball_n": len(balls),
            "ball_prelaunch": sum(x["pre_launch"] for x in balls),
            "lead_s_quantiles": np.quantile(leads, [0, .25, .5, .75, 1]).round(3).tolist() if leads else None,
            "lead_s_mean": float(np.mean(leads)) if leads else None,
            "lead_ge_0.43_share": float(np.mean([x >= 0.43 for x in leads])) if leads else None,
            "hits_secondary": sum(x["hit"] for x in balls), "balls": balls}
    t = out["arms"]["TTC_d321"]
    first1 = t["null_fa_0_1s"] + len(t["reset_check_alarms"])
    out["gates"] = {
        "g1_null_fa_le3": t["null_fa"] <= 3,
        "g2_reset_check_le1": len(t["reset_check_alarms"]) <= 1, "g2_first_1s_64envs_le2": first1 <= 2,
        "g3_scores_c2": all(abs(x["score"] - C2) < 1e-4 for x in t["null_alarms"]),
        "g3_replay_no_detection": "d448_null_replay.py 결과로 채움",
        "g4_checks_and_contact": bool(d["gate"]["pass"])}
    (ROOT / "reports/d448/diag_summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
    for arm, v in out["arms"].items():
        print(arm, {k: v[k] for k in v if k not in ("balls",)})
    print(out["gates"])


if __name__ == "__main__":
    main()

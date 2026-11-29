"""D451 B - G1sym 개선 원인 분해 (D443 · D445 · D450, 조준 0.15, 원시 npz에서 다시 잼, CPU).

방향 = 왼쪽(방위 > 0, 정면 밖) · 오른쪽 · 정면(|방위| < 5°). 사건 = f4_v3_plan.episode_events(사전등록 정의):
첫 교차(점수 ≥ 임계인 첫 프레임 - 확정 전) · 래치 경보(확정 2프레임) · 명령 작동 · 옆 이동 시작(2 cm) · 접촉 시 옆 변위 · 실패 원인.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import f4_v3_plan as vp   # noqa: E402

RUNS = {"D443": "reports/d443/pilot_main.json", "D445": "reports/d445/pilot_main.json", "D450": "reports/d450/confirm_main.json"}
THR = {"G0": 0.210976, "G1sym": 0.201467, "TTC_d321": 0.388309}


def direction(p):
    if abs(p["bearing_deg"]) < vp.FRONTAL_DEG:
        return "frontal"
    return "left" if p["bearing_deg"] > 0 else "right"


def episodes():
    for run, path in RUNS.items():
        d = json.loads((ROOT / path).read_text())
        flight = float(d["flight_s"])
        for b in d["blocks"]:
            if b.get("kind") != "gf" or b["angle"] not in THR or abs(float(b.get("aim_m", 0.15)) - 0.15) > 1e-9:
                continue
            for r in b["episodes"]:
                z = np.load(ROOT / r["file"])
                for e, (hb, p) in enumerate(zip(r["episode_records"]["has_ball"], r["plan"])):
                    if not hb or p is None:
                        continue
                    rec = {k: z[k][:, e] for k in ("alarm", "side", "cmd_vy", "root_pos", "root_quat", "ball_uvz", "hit")}
                    ev = vp.episode_events(rec, launch_step=int(p["launch_step"]), flight_s=flight)
                    sc = z["score"][:, e]
                    above = np.flatnonzero(sc >= THR[b["angle"]] - 1e-9)
                    t_first = None if not len(above) else float((above[0] + 1) * vp.POLICY_DT_S)
                    lat_contact = None
                    if ev["hit"] and ev["t_alarm_s"] is not None:
                        i_a = int(round(ev["t_alarm_s"] / vp.POLICY_DT_S)) - 1
                        axis = vp.lateral_axis(rec["root_quat"][i_a])
                        pos = np.asarray(rec["root_pos"], float)
                        i_h = int(round(ev["t_first_contact_s"] / vp.POLICY_DT_S)) - 1
                        lat_contact = float(abs((pos[i_h, :2] - pos[i_a, :2]) @ axis))
                    cause = vp.failure_cause(ev, frontal=abs(p["bearing_deg"]) < vp.FRONTAL_DEG,
                                             aim_dy=float(p["aim_dy_m"]), bearing=float(p["bearing_deg"]))
                    dir_err = None
                    if abs(p["bearing_deg"]) >= vp.FRONTAL_DEG and ev["cmd_sign"] is not None:
                        dir_err = ev["cmd_sign"] != -np.sign(p["bearing_deg"])
                    yield {"run": run, "arm": b["angle"], "dir": direction(p), "avoid": not ev["hit"], "lead": ev["lead_s"],
                           "pre": ev["pre_launch_alarm"], "first_cross_to_latch": (None if t_first is None or ev["t_alarm_s"] is None else ev["t_alarm_s"] - t_first),
                           "latch_to_cmd": (None if ev["t_cmd_effective_s"] is None or ev["t_alarm_s"] is None else ev["t_cmd_effective_s"] - ev["t_alarm_s"]),
                           "alarm_to_move": ev["alarm_to_move_s"], "lat_at_contact": lat_contact, "cause": cause, "dir_err": dir_err}


def q(x):
    x = [v for v in x if v is not None]
    return None if not x else [round(float(v), 3) for v in np.quantile(x, [.25, .5, .75])]


def main():
    E = list(episodes())
    out = {"by_run_arm_dir": {}, "lead_bins": {}, "n": len(E)}
    for run in RUNS:
        for arm in THR:
            for dr in ("left", "right", "frontal", "all"):
                S = [x for x in E if x["run"] == run and x["arm"] == arm and (dr == "all" or x["dir"] == dr)]
                if not S:
                    continue
                causes = {}
                for x in S:
                    if x["cause"]:
                        causes[x["cause"]] = causes.get(x["cause"], 0) + 1
                out["by_run_arm_dir"][f"{run}|{arm}|{dr}"] = {
                    "n": len(S), "avoid": sum(x["avoid"] for x in S), "avoid_rate": round(sum(x["avoid"] for x in S) / len(S), 3),
                    "lead_q": q([x["lead"] for x in S if not x["pre"]]), "first_cross_to_latch_q": q([x["first_cross_to_latch"] for x in S]),
                    "latch_to_cmd_q": q([x["latch_to_cmd"] for x in S]), "alarm_to_move_q": q([x["alarm_to_move"] for x in S]),
                    "lat_at_contact_q_hits": q([x["lat_at_contact"] for x in S if not x["avoid"]]),
                    "dir_err": sum(1 for x in S if x["dir_err"]), "dir_n": sum(1 for x in S if x["dir_err"] is not None),
                    "failure_causes": causes}
    # 0.43 s - 선행 구간별 회피율 (D450, 팔별 · 전체)
    bins = [(-9, 0.30), (0.30, 0.36), (0.36, 0.40), (0.40, 0.43), (0.43, 0.46), (0.46, 9)]
    for arm in list(THR) + ["all"]:
        S = [x for x in E if x["run"] == "D450" and (arm == "all" or x["arm"] == arm) and x["lead"] is not None and not x["pre"] and x["dir"] != "frontal"]
        out["lead_bins"][arm] = [{"lead": f"[{a}, {b})", "n": len([x for x in S if a <= x["lead"] < b]),
                                  "avoid_rate": (round(np.mean([x["avoid"] for x in S if a <= x["lead"] < b]), 3) if [x for x in S if a <= x["lead"] < b] else None)} for a, b in bins]
    (ROOT / "reports/d451/mechanism.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
    for k, v in out["by_run_arm_dir"].items():
        print(k, v["n"], v["avoid_rate"], "lead", v["lead_q"], "x→latch", v["first_cross_to_latch_q"], "latch→cmd", v["latch_to_cmd_q"],
              "→move", v["alarm_to_move_q"], "latHit", v["lat_at_contact_q_hits"], "dirErr", f"{v['dir_err']}/{v['dir_n']}", v["failure_causes"])
    for arm, v in out["lead_bins"].items():
        print("lead bins", arm, [(b["lead"], b["n"], b["avoid_rate"]) for b in v])


if __name__ == "__main__":
    main()

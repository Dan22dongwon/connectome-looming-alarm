"""D443 판독 (CPU) - G0 대 G1sym 같은 공 짝 · 좌우 경보 선행 · 거울 짝 · 헛경보 · 물리 접촉 대 운동학.

    CUDA_VISIBLE_DEVICES= env -u PYTHONPATH ~/miniforge3/envs/isaac_env/bin/python scripts/d443_report.py --label main

통계 규칙(D443): 정확 McNemar + 같은 조건부 정확 구간(`f4_paired_stats.paired_report`). Newcombe는 보조.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import f4_paired_stats as ps     # noqa: E402
import f4_v3_plan as vp          # noqa: E402


def q(v):
    v = [x for x in v if x is not None]
    if not v:
        return None
    a = np.asarray(v, float)
    return {"n": int(a.size), "median": float(np.median(a)), "p25": float(np.percentile(a, 25)),
            "p75": float(np.percentile(a, 75))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="main")
    ap.add_argument("--no-kinematic", action="store_true")
    a = ap.parse_args()
    raw = json.loads((ROOT / "reports/d443" / f"pilot_{a.label}.json").read_text(encoding="utf-8"))
    flight = float(raw["flight_s"])
    kin = None
    if not a.no_kinematic:
        from f4_v3_report import Kin
        kin = Kin(raw["joint_names"])
    rows = []
    for blk in raw["blocks"]:
        for ep in blk["episodes"]:
            rec = dict(np.load(ROOT / ep["file"]))
            er = ep["episode_records"]
            for e, p in enumerate(ep["plan"]):
                one = {k: v[:, e] for k, v in rec.items()}
                row = {"block": blk["name"], "kind": blk["kind"], "decoder": blk.get("decoder"),
                       "aim_m": blk.get("aim_m"), "ep": ep["ep"], "env": e, "has_ball": p is not None,
                       "hit": bool(er["hit"][e]) if p is not None else None, "fell": bool(er["fell"][e])}
                if p is not None:
                    ev = vp.episode_events(one, p["launch_step"], flight)
                    row.update({"bearing_deg": p["bearing_deg"], "aim_dy_m": p["aim_dy_m"],
                                "side": "left" if p["bearing_deg"] > 0 else "right", "frontal": p["frontal"],
                                "mirror_of": p.get("mirror_of"), **ev})
                    row["alarm_in_time"] = (ev["t_alarm_s"] is not None and not ev["pre_launch_alarm"]
                                            and (ev["lead_s"] or 0) > 0)
                    if not p["frontal"] and ev.get("cmd_sign") is not None:
                        row["direction_error"] = ev["cmd_sign"] != (-1.0 if p["bearing_deg"] > 0 else 1.0)
                    if kin is not None:
                        k = kin.min_gap(rec, e, p["launch_step"], flight)
                        row["kin_gap_m"] = None if k is None else k["min_gap_m"]
                        row["hit_kinematic"] = None if k is None else bool(k["min_gap_m"] < 0)
                else:
                    row["null_alarm"] = bool((one["alarm"] > 0.5).any())
                    evn = vp.episode_events(one, 10 ** 6, flight)
                    row.update({k: evn.get(k) for k in ("t_release_s", "stop_after_release_s",
                                                         "travel_after_release_m", "stopped_in_episode")})
                pos = one["root_pos"]
                if row.get("t_release_s") is not None:
                    row["runaway"] = bool((row.get("travel_after_release_m") or 0) > 1.0 or not row.get("stopped_in_episode"))
                else:
                    row["runaway"] = float(np.linalg.norm(pos[:, :2] - pos[0, :2], axis=1).max()) > 1.0
                rows.append(row)
    S = {}
    for blk in sorted({r["block"] for r in rows}):
        rs = [r for r in rows if r["block"] == blk]
        ball = [r for r in rs if r["has_ball"]]
        null = [r for r in rs if not r["has_ball"]]
        s = {"ball": len(ball), "avoid": sum(not r["hit"] for r in ball), "fell": sum(r["fell"] for r in rs),
             "runaway": sum(r["runaway"] for r in rs),
             "kinematic_agree": [sum(1 for r in ball if r.get("hit_kinematic") is not None and r["hit_kinematic"] == r["hit"]),
                                 sum(1 for r in ball if r.get("hit_kinematic") is not None)]}
        if blk.startswith("gf_"):
            s.update({
                "alarm_in_time": sum(r["alarm_in_time"] for r in ball), "pre_launch": sum(r["pre_launch_alarm"] for r in ball),
                "lead": q([r["lead_s"] for r in ball if r["alarm_in_time"]]),
                "lead_left": q([r["lead_s"] for r in ball if r["alarm_in_time"] and r["side"] == "left"]),
                "lead_right": q([r["lead_s"] for r in ball if r["alarm_in_time"] and r["side"] == "right"]),
                "avoid_left": [sum(1 for r in ball if r["side"] == "left" and not r["hit"]), sum(1 for r in ball if r["side"] == "left")],
                "avoid_right": [sum(1 for r in ball if r["side"] == "right" and not r["hit"]), sum(1 for r in ball if r["side"] == "right")],
                "avoid_frontal": [sum(1 for r in ball if r["frontal"] and not r["hit"]), sum(1 for r in ball if r["frontal"])],
                "direction_error": [sum(1 for r in ball if r.get("direction_error")), sum(1 for r in ball if r.get("direction_error") is not None)],
                "null_false_alarm": [sum(r["null_alarm"] for r in null), len(null)],
                "alarm_to_move_s": q([r.get("alarm_to_move_s") for r in ball]),
                "stop_after_release_s": q([r.get("stop_after_release_s") for r in ball]),
                "travel_after_release_m": q([r.get("travel_after_release_m") for r in ball])})
            s["lr_gap_s"] = (None if not s["lead_left"] or not s["lead_right"]
                             else s["lead_left"]["median"] - s["lead_right"]["median"])
        S[blk] = s
    # 짝: 같은 공(같은 조준 · 같은 환경) G0 대 G1sym
    paired = {}
    for scope in ("0.00", "0.15", "pooled", "left", "right"):
        cells = [0, 0, 0, 0]
        dl = []
        for aim in (0.0, 0.15):
            if scope in ("0.00", "0.15") and abs(aim - float(scope)) > 1e-9:
                continue
            g0 = {r["env"]: r for r in rows if r["block"] == f"gf_G0_{aim:.2f}" and r["has_ball"]}
            g1 = {r["env"]: r for r in rows if r["block"] == f"gf_G1sym_{aim:.2f}" and r["has_ball"]}
            for e in sorted(set(g0) & set(g1)):
                if scope in ("left", "right") and g0[e]["side"] != scope:
                    continue
                a0, a1 = not g0[e]["hit"], not g1[e]["hit"]
                cells[0 if a0 and a1 else 1 if a0 else 2 if a1 else 3] += 1
                if g0[e]["alarm_in_time"] and g1[e]["alarm_in_time"]:
                    dl.append(g1[e]["lead_s"] - g0[e]["lead_s"])
        if sum(cells):
            paired[scope] = {**ps.paired_report(*cells), "lead_g1_minus_g0": q(dl),
                             "labels": "only1 = G0만 회피 · only2 = G1sym만 회피"}
    # 거울 짝 안의 좌우 선행 차 (같은 해독기 · 같은 발사 시각)
    mirror = {}
    for dec in ("G0", "G1sym"):
        d = []
        for aim in (0.0, 0.15):
            rs = {r["env"]: r for r in rows if r["block"] == f"gf_{dec}_{aim:.2f}" and r["has_ball"]}
            for e, r in rs.items():
                if r["mirror_of"] is not None and r["mirror_of"] in rs:
                    L, R = rs[r["mirror_of"]], r
                    if L["alarm_in_time"] and R["alarm_in_time"]:
                        d.append(L["lead_s"] - R["lead_s"])
        mirror[dec] = q(d)
    out = {"label": a.label, "gate": raw.get("gate"), "summary": S, "paired_G0_vs_G1sym": paired,
           "mirror_lead_left_minus_right": mirror, "rows": rows,
           "worker_calibration": {k: v.get("calibration") for k, v in (raw.get("worker_reports") or {}).items()},
           "timings_s": raw.get("timings_s")}
    (ROOT / "reports/d443" / f"pilot_summary_{a.label}.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1, default=float))
    for k, v in S.items():
        print(k, json.dumps({x: v[x] for x in v if x not in ("alarm_to_move_s", "stop_after_release_s", "travel_after_release_m")}, ensure_ascii=False, default=float))
    for k, v in paired.items():
        print("짝", k, {x: (round(v[x], 4) if isinstance(v[x], float) else v[x]) for x in ("both", "only1", "only2", "neither", "diff_2_minus_1", "mcnemar_exact_p", "diff_ci95_conditional_exact")}, "선행차", v["lead_g1_minus_g0"])
    print("거울 좌−우", mirror)


if __name__ == "__main__":
    main()

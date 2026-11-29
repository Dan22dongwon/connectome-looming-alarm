"""D441 V3 판독 (CPU) - 같은 시간축 기록 → 사건 시각 · 물리 접촉 대 운동학 예측 · 짝 비교 · 실패 원인.

    CUDA_VISIBLE_DEVICES= env -u PYTHONPATH ~/miniforge3/envs/isaac_env/bin/python scripts/f4_v3_report.py --label main

물리 접촉 `[확실: 정의]` = DodgeVecEnv의 공 거른 접촉 센서(> 1 N, 공 첫 착지 전, 전신).
운동학 예측 `[확실: 정의]` = 기록된 몸통 자세·관절각 37개의 FK + USD 충돌 볼록 껍질 32개(D440 ③ 모형)와
공의 **탄도 재구성**(발사 뒤 첫 두 프레임으로 맞춘 포물선, 로봇 반응 없음) 사이 최소 간격 < 0 → 맞음.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import f4_v3_plan as vp      # noqa: E402

G = 9.81
R_BALL = 0.12
RUNAWAY_M = 1.0              # f4_init_pose.RUNAWAY_M


def q(v):
    v = np.asarray([x for x in v if x is not None], float)
    if v.size == 0:
        return None
    return {"n": int(v.size), "median": float(np.median(v)), "p25": float(np.percentile(v, 25)),
            "p75": float(np.percentile(v, 75)), "min": float(v.min()), "max": float(v.max())}


def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c - h, c + h]


class Kin:
    """운동학 최소 간격 (d440_hit_geometry의 모형 그대로)."""

    def __init__(self, joint_names):
        import d440_hit_geometry as hg

        self.hg = hg
        self.links, self.joints, self.hulls = hg.load_hulls()
        self.names = list(joint_names)

    def geom(self, pos, quat, jp):
        import d434_g1_visual_check as vc

        x, y, z, w = quat
        pose = vc.fk(self.links, self.joints, vc.T(vc.quat_wxyz_to_R(w, x, y, z), np.array(pos, float)),
                     dict(zip(self.names, [float(v) for v in jp])))
        return self.hg.world_hulls(pose, self.hulls)

    def min_gap(self, rec, e, launch_step, flight):
        """(최소 간격 m, 그 링크, 그 시각 s, 탄도 맞춤 잔차 m)."""
        bp = rec["ball_pos"][:, e].astype(float)
        T = bp.shape[0]
        t = (np.arange(T) + 1) * vp.POLICY_DT_S
        i1 = launch_step                         # 스텝 launch_step+1 끝 = 발사 뒤 첫 프레임
        if i1 + 2 >= T:
            return None
        t1 = t[i1]
        v = (bp[i1 + 1] - bp[i1]) / vp.POLICY_DT_S + np.array([0, 0, 0.5 * G * vp.POLICY_DT_S])
        p1 = bp[i1]

        def path(tt):
            s = tt - t1
            return p1 + v * s + np.array([0, 0, -0.5 * G * s * s])
        # 잔차: 물리 접촉 전 프레임에서 기록 위치 대 재구성
        hit = rec["hit"][:, e] > 0.5
        last = int(np.flatnonzero(hit)[0]) - 1 if hit.any() else min(T - 1, i1 + int(flight / vp.POLICY_DT_S))
        res = max((float(np.linalg.norm(path(t[i]) - bp[i])) for i in range(i1, max(i1 + 1, last + 1))), default=0.0)
        t_arr = launch_step * vp.POLICY_DT_S + flight
        cache = {}
        best = (1e9, None, None)
        tt = t_arr - 0.25
        while tt <= t_arr + 0.25:
            p = path(tt)
            if p[2] < R_BALL:
                break
            i = int(np.clip(np.searchsorted(t, tt) - 1, 0, T - 2))
            a = (tt - t[i]) / vp.POLICY_DT_S
            ds = []
            for j in (i, i + 1):
                if j not in cache:
                    cache[j] = self.geom(rec["root_pos"][j, e], rec["root_quat"][j, e], rec["joint_pos"][j, e])
                ds.append(self.hg.min_dist(p, cache[j]))
            d = (1 - a) * ds[0][0] + a * ds[1][0]
            if d < best[0]:
                best = (d, ds[0][1], tt)
            tt += 0.001
        return {"min_gap_m": best[0] - R_BALL, "link": best[1], "t_s": best[2], "fit_residual_m": res}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="main")
    ap.add_argument("--no-kinematic", action="store_true")
    a = ap.parse_args()
    raw = json.loads((ROOT / "reports/d441" / f"v3_{a.label}.json").read_text(encoding="utf-8"))
    flight = float(raw["flight_s"])
    kin = None if a.no_kinematic else Kin(raw["joint_names"])
    rows = []
    for blk in raw["blocks"]:
        for ep in blk["episodes"]:
            rec = dict(np.load(ROOT / ep["file"]))
            er = ep["episode_records"]
            names = er.get("hit_body_names") or []
            for e, p in enumerate(ep["plan"]):
                one = {k: v[:, e] if v.ndim >= 2 else v for k, v in rec.items()}
                row = {"block": blk["name"], "kind": blk["kind"], "angle": blk.get("angle"),
                       "aim_m": blk.get("aim_m"), "ep": ep["ep"], "env": e, "has_ball": p is not None,
                       "hit_physical": bool(er["hit"][e]) if p is not None else None,
                       "fell": bool(er["fell"][e])}
                if p is not None:
                    row.update({"bearing_deg": p["bearing_deg"], "aim_dy_m": p["aim_dy_m"],
                                "frontal": p["frontal"], "launch_step": p["launch_step"]})
                    ev = vp.episode_events(one, p["launch_step"], flight)
                    row.update(ev)
                    hb = er["hit_body"][e]
                    row["hit_body"] = names[hb] if (row["hit_physical"] and 0 <= hb < len(names)) else None
                    if kin is not None:
                        k = kin.min_gap(rec, e, p["launch_step"], flight)
                        row["kinematic"] = k
                        row["hit_kinematic"] = None if k is None else bool(k["min_gap_m"] < 0)
                    if blk["kind"] == "gf":
                        row["failure_cause"] = vp.failure_cause(ev, frontal=p["frontal"], aim_dy=p["aim_dy_m"],
                                                                bearing=p["bearing_deg"])
                        if not p["frontal"] and ev.get("cmd_sign") is not None:
                            row["direction_error"] = ev["cmd_sign"] != (-1.0 if p["bearing_deg"] > 0 else 1.0)
                else:
                    al = one["alarm"] > 0.5
                    row["null_alarm"] = bool(al.any())
                    row["null_moved"] = bool((np.abs(one["cmd_vy"]) > 1e-6).any())
                    evn = vp.episode_events(one, 10 ** 6, flight)
                    row.update({k: evn[k] for k in ("t_release_s", "stop_after_release_s",
                                                    "travel_after_release_m", "stopped_in_episode") if k in evn})
                pos = one["root_pos"]
                row["max_drift_m"] = float(np.linalg.norm(pos[:, :2] - pos[0, :2], axis=1).max())
                # 폭주 (사전등록): 회피를 명령한 에피소드는 **해제 뒤** 추가 이동 > 1.0 m 또는 에피소드 안에 정지 못함,
                # 명령이 없던 에피소드는 시작점에서 1.0 m 넘게 벗어남 (f4_init_pose.RUNAWAY_M)
                if row.get("t_release_s") is not None:
                    row["runaway"] = bool((row.get("travel_after_release_m") or 0.0) > RUNAWAY_M
                                          or not row.get("stopped_in_episode"))
                else:
                    row["runaway"] = row["max_drift_m"] > RUNAWAY_M
                rows.append(row)
    out = {"label": a.label, "gate": raw.get("gate"), "rows": rows, "summary": {}}
    S = out["summary"]
    for kind in ("no_dodge", "gf"):
        for blk in sorted({r["block"] for r in rows if r["kind"] == kind}):
            rs = [r for r in rows if r["block"] == blk]
            ball = [r for r in rs if r["has_ball"]]
            null = [r for r in rs if not r["has_ball"]]
            avoid = sum(1 for r in ball if not r["hit_physical"])
            s = {"ball": len(ball), "avoid": avoid, "avoid_rate": avoid / len(ball) if ball else None,
                 "avoid_ci95": wilson(avoid, len(ball)),
                 "frontal": {"n": sum(r["frontal"] for r in ball),
                             "avoid": sum(1 for r in ball if r["frontal"] and not r["hit_physical"])},
                 "lateral": {"n": sum(not r["frontal"] for r in ball),
                             "avoid": sum(1 for r in ball if not r["frontal"] and not r["hit_physical"])},
                 "kinematic_agree": (sum(1 for r in ball if r.get("hit_kinematic") is not None
                                         and r["hit_kinematic"] == r["hit_physical"]),
                                     sum(1 for r in ball if r.get("hit_kinematic") is not None)),
                 "hit_body": {}, "fell": sum(r["fell"] for r in rs), "runaway": sum(r["runaway"] for r in rs)}
            for r in ball:
                if r.get("hit_body"):
                    s["hit_body"][r["hit_body"]] = s["hit_body"].get(r["hit_body"], 0) + 1
            if kind == "gf":
                s.update({
                    "alarm_rate": sum(1 for r in ball if r.get("t_alarm_s") is not None and not r["pre_launch_alarm"]) / len(ball),
                    "pre_launch_alarms": sum(1 for r in ball if r.get("pre_launch_alarm")),
                    "lead_s": q([r["lead_s"] for r in ball if r.get("lead_s") is not None and not r["pre_launch_alarm"]]),
                    "t_visible_after_launch_s": q([r["t_visible_s"] - r["t_launch_s"] for r in ball if r.get("t_visible_s")]),
                    "t_gf_entry_after_launch_s": q([r["t_gf_entry_s"] - r["t_launch_s"] for r in ball if r.get("t_gf_entry_s")]),
                    "alarm_to_move_s": q([r.get("alarm_to_move_s") for r in ball]),
                    "lateral_at_arrival_m": q([abs(r["lateral_at_arrival_m"]) for r in ball if r.get("lateral_at_arrival_m") is not None]),
                    "min_gap_m": q([r["kinematic"]["min_gap_m"] for r in ball if r.get("kinematic")]),
                    "direction_error": [sum(1 for r in ball if r.get("direction_error")),
                                        sum(1 for r in ball if r.get("direction_error") is not None)],
                    "failure_causes": {}, "null_episodes": len(null),
                    "null_false_alarm": sum(r["null_alarm"] for r in null),
                    "stop_after_release_s": q([r.get("stop_after_release_s") for r in ball]),
                    "travel_after_release_m": q([r.get("travel_after_release_m") for r in ball]),
                    "not_stopped": sum(1 for r in ball if r.get("t_release_s") is not None and not r.get("stopped_in_episode")),
                })
                for r in ball:
                    if r.get("failure_cause"):
                        s["failure_causes"][r["failure_cause"]] = s["failure_causes"].get(r["failure_cause"], 0) + 1
            S[blk] = s
    # 짝 비교 A 대 B (같은 조준 · 같은 환경 = 같은 공)
    pairs = {}
    for aim in vp.AIMS_M:
        A = {r["env"]: r for r in rows if r["block"] == f"gf_A_{aim:.2f}" and r["has_ball"]}
        B = {r["env"]: r for r in rows if r["block"] == f"gf_B_{aim:.2f}" and r["has_ball"]}
        common = sorted(set(A) & set(B))
        if not common:
            continue
        cells = {"both_avoid": 0, "A_only": 0, "B_only": 0, "both_hit": 0}
        dl = []
        for e in common:
            a_ok, b_ok = not A[e]["hit_physical"], not B[e]["hit_physical"]
            cells["both_avoid" if a_ok and b_ok else "A_only" if a_ok else "B_only" if b_ok else "both_hit"] += 1
            if A[e].get("lead_s") is not None and B[e].get("lead_s") is not None:
                dl.append(A[e]["lead_s"] - B[e]["lead_s"])
        pairs[f"{aim:.2f}"] = {"pairs": len(common), **cells, "lead_A_minus_B_s": q(dl),
                               "note": "[탐색] 표본이 작아 각도 우열을 정하지 않는다"}
    out["paired_A_vs_B"] = pairs
    p = ROOT / "reports/d441" / f"v3_summary_{a.label}.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
    for k, v in S.items():
        print(k, {kk: v[kk] for kk in ("ball", "avoid", "avoid_rate", "frontal", "lateral", "kinematic_agree")},
              {kk: v.get(kk) for kk in ("lead_s", "direction_error", "null_false_alarm", "failure_causes")})
    print(json.dumps(pairs, ensure_ascii=False))


if __name__ == "__main__":
    main()

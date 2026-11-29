"""D445 D 판독 (CPU) - 6팔(G0 · G1sym · TTC · KEEPW1 · NO-DODGE(관문 블록) · ORACLE) 같은 공 짝 · 주/보조 비교 · 발사 전 경보 민감도 · 검정력 갱신.
D443 판독을 복사해 팔 일반화만 했다.

(아래는 D443 판독 설명)
D443 판독 (CPU) - G0 대 G1sym 같은 공 짝 · 좌우 경보 선행 · 거울 짝 · 헛경보 · 물리 접촉 대 운동학.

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
    raw = json.loads((ROOT / "reports/d445" / f"pilot_{a.label}.json").read_text(encoding="utf-8"))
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
                nm = blk["name"]
                if nm.startswith("gate_aim"):
                    arm, aim_b = "NODODGE", float(nm.replace("gate_aim", ""))
                elif nm.startswith("gate_far") or nm.startswith("resetcheck"):
                    arm, aim_b = nm, None
                else:
                    arm, aim_b = blk.get("decoder"), blk.get("aim_m")
                row = {"block": nm, "kind": blk.get("kind", "gate"), "arm": arm,
                       "aim_m": aim_b, "ep": ep["ep"], "env": e, "has_ball": p is not None,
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
        if blk.startswith("gf_") or blk.startswith("gate_aim"):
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
    # 짝: 같은 공(같은 조준 · 같은 환경 번호) - 팔 X 대 팔 Y
    import math

    def arm_rows(arm, aim):
        return {r["env"]: r for r in rows if r.get("arm") == arm and r.get("aim_m") is not None
                and abs(r["aim_m"] - aim) < 1e-9 and r["has_ball"]}

    def pair(x, y, aims, pre_fail=False):
        cells = [0, 0, 0, 0]
        for aim in aims:
            X, Y = arm_rows(x, aim), arm_rows(y, aim)
            for e in sorted(set(X) & set(Y)):
                ax = not X[e]["hit"] and not (pre_fail and X[e].get("pre_launch_alarm"))
                ay = not Y[e]["hit"] and not (pre_fail and Y[e].get("pre_launch_alarm"))
                cells[0 if ax and ay else 1 if ax else 2 if ay else 3] += 1
        return ps.paired_report(*cells) if sum(cells) else None
    arms = ["G0", "G1sym", "TTC", "KEEPW1", "ORACLE", "NODODGE"]
    paired = {}
    for x, y in (("G0", "TTC"), ("G1sym", "TTC"), ("G0", "G1sym"), ("G0", "KEEPW1"), ("G1sym", "KEEPW1"),
                 ("TTC", "ORACLE"), ("G0", "ORACLE"), ("NODODGE", "G0"), ("NODODGE", "TTC")):
        for scope, aims in (("0.15", (0.15,)), ("0.00", (0.0,)), ("pooled", (0.0, 0.15))):
            r = pair(x, y, aims)
            if r:
                paired[f"{x}_vs_{y}@{scope}"] = {**r, "sens_prelaunch_as_failure": pair(x, y, aims, True),
                                                 "labels": f"only1 = {x}만 회피 · only2 = {y}만 회피"}
    # 검정력 갱신 (주 비교 불일치율로 128쌍 확인 실험) - 근사식 (Connor 1987)
    prim = paired.get("G0_vs_TTC@0.15")
    power = None
    if prim:
        n = prim["pairs"]
        pd_ = (prim["only1"] + prim["only2"]) / n
        delta = abs(prim["only2"] - prim["only1"]) / n
        za, zb = 1.959964, 0.841621

        def need(pd, d):
            if d <= 0 or pd <= d * d:
                return None
            return math.ceil((za * math.sqrt(pd) + zb * math.sqrt(pd - d * d)) ** 2 / d ** 2)

        def pw(pd, d, m):
            if d <= 0 or pd <= d * d:
                return None
            from statistics import NormalDist
            z = (d * math.sqrt(m) - za * math.sqrt(pd)) / math.sqrt(pd - d * d)
            return NormalDist().cdf(z)
        power = {"observed_discordance": pd_, "observed_abs_diff": delta,
                 "pairs_for_80pct_power_at_observed": need(pd_, delta),
                 "power_128_pairs_at_observed": pw(pd_, delta, 128),
                 "power_128_pairs_at_0.15": pw(max(pd_, 0.15 ** 2 + 1e-6), 0.15, 128),
                 "note": "[추정] 탐색 불일치율로 계산한 근사 - 확인 실험의 표본 결정용, 탐색 씨 재사용 금지"}
    mirror = None
    out = {"label": a.label, "gate": raw.get("gate"), "reset_check": raw.get("reset_check"), "summary": S,
           "paired": paired, "power_update": power, "rows": rows, "primary": raw.get("primary"), "secondary": raw.get("secondary"),
           "worker_calibration": {k: v.get("calibration") for k, v in (raw.get("worker_reports") or {}).items()},
           "timings_s": raw.get("timings_s")}
    (ROOT / "reports/d445" / f"pilot_summary_{a.label}.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1, default=float))
    for k, v in S.items():
        print(k, json.dumps({x: v[x] for x in v if x not in ("alarm_to_move_s", "stop_after_release_s", "travel_after_release_m")}, ensure_ascii=False, default=float))
    for k, v in paired.items():
        print("짝", k, {x: (round(v[x], 4) if isinstance(v[x], float) else v[x]) for x in ("both", "only1", "only2", "neither", "diff_2_minus_1", "mcnemar_exact_p")})
    print("검정력", power)


if __name__ == "__main__":
    main()

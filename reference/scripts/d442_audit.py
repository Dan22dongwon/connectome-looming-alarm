"""D442 - D441 원시 기록 전수 감사 (CPU). 기존 결과·사전등록은 바꾸지 않고 새 파일에만 쓴다.

입력: results/f4/f4_gf_closed_loop_d441.json (에피소드 줄) · reports/d441/v3_main.json (실행 기록) ·
      reports/d442/{mirror_replay,gf_sides,hit_needed_aim0.0,hit_needed_aim0.15}.json
출력: results/f4/f4_d441_audit_d442.json

    python3 scripts/d442_audit.py
"""
from __future__ import annotations

import datetime
import hashlib
import json
import math
import random
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load(p):
    return json.loads((ROOT / p).read_text(encoding="utf-8"))


def binom_two_sided(k, n):
    if n == 0:
        return None
    k = min(k, n - k)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired_stats(A, B, seed=20261127, reps=20000):
    """A, B: 같은 공 짝의 회피(참/거짓) 목록. 차이 = B − A 회피율. 부트스트랩 95 % (짝 단위)."""
    n = len(A)
    cells = {"both_avoid": 0, "A_only": 0, "B_only": 0, "both_hit": 0}
    for a, b in zip(A, B):
        cells["both_avoid" if a and b else "A_only" if a else "B_only" if b else "both_hit"] += 1
    d = (sum(B) - sum(A)) / n
    rng = random.Random(seed)
    idx = list(range(n))
    boots = []
    for _ in range(reps):
        s = [rng.choice(idx) for _ in idx]
        boots.append((sum(B[i] for i in s) - sum(A[i] for i in s)) / n)
    boots.sort()
    return {"pairs": n, **cells, "A_avoid": sum(A), "B_avoid": sum(B), "diff_B_minus_A": d,
            "diff_ci95_bootstrap": [boots[int(0.025 * reps)], boots[int(0.975 * reps) - 1]],
            "mcnemar_exact_p": binom_two_sided(cells["A_only"], cells["A_only"] + cells["B_only"]),
            "note": "[탐색] 사전등록에 우열 판정 없음 - 유의해도 각도 B의 우월성을 주장하지 않는다"}


def main():
    res = load("results/f4/f4_gf_closed_loop_d441.json")
    raw = load("reports/d441/v3_main.json")
    rows = res["rows"]
    gf = [r for r in rows if r["block"].startswith("gf_")]
    ball = [r for r in gf if r["has_ball"]]
    null = [r for r in gf if not r["has_ball"]]
    gate = [r for r in rows if r["block"].startswith("gate_")]
    flight = raw["flight_s"]

    # ---------------------------------------------------------- 1. 표본 ------ #
    counts = {
        "unit": "[확실] 모든 수는 **에피소드**(환경 하나 · 에피소드 하나) 단위다. 카메라 프레임 단위 수는 없다. 실행은 본 실행 1회(label main)이고 연기 실행(label smoke)은 집계에서 뺐다",
        "runs": {"main": "reports/d441/v3_main.json (1회, 재시도 없음)", "smoke": "reports/d441/v3_smoke.json (배선·시간 측정, 사전등록대로 결과 제외)"},
        "init_failures": {"pose1_gate_problems_total": raw["pose1_gate_problems_total"],
                          "runtime_problems": raw["r0clip_runtime"]["problems"],
                          "invalid_or_retried_episodes": 0},
        "gf_ball_episodes": {b: sum(1 for r in ball if r["block"] == b) for b in sorted({r["block"] for r in ball})},
        "gf_ball_total": len(ball), "gf_null_total": len(null),
        "no_dodge": {b: {"hit": sum(r["hit_physical"] for r in gate if r["block"] == b),
                         "of": sum(1 for r in gate if r["block"] == b)} for b in sorted({r["block"] for r in gate})},
        "alarm_in_ball_episodes": {
            "after_launch_and_before_arrival": sum(1 for r in ball if r["t_alarm_s"] is not None and not r["pre_launch_alarm"] and (r["lead_s"] or 0) > 0),
            "before_launch": sum(1 for r in ball if r["pre_launch_alarm"]),
            "none": sum(1 for r in ball if r["t_alarm_s"] is None), "of": len(ball)},
        "null_false_alarm": {"alarm": sum(r["null_alarm"] for r in null), "of": len(null)},
        "avoid": {"avoid": sum(not r["hit_physical"] for r in ball), "hit": sum(r["hit_physical"] for r in ball), "of": len(ball)},
        "erratum_d441_report": {
            "79": "[확실] D441 보고·결정 줄의 '실패 79건(49/79)'은 **틀린 산수**다. 실패 = 128 − 58 = **70**이고 49+12+6+3 = 70이다",
            "255/256": "[확실] D441의 '경보율 255/256'은 **틀린 분모**다. 공 에피소드는 128개다: 발사 뒤 경보 127 · 발사 전 경보 1 · 무경보 0. 무공 128개 중 헛경보 1",
        },
    }
    # ---------------------------------------------------------- 2. 원인 ------ #
    need = {}
    for f in ("reports/d442/hit_needed_aim0.0.json", "reports/d442/hit_needed_aim0.15.json"):
        for c in load(f)["cases"]:
            need[(c["bearing_deg"], round(c["aim_dy_m"], 2), c["dodge"])] = c["lead_needed_s"]
    reg = {}
    for r in ball:
        if r["hit_physical"]:
            reg[r["failure_cause"]] = reg.get(r["failure_cause"], 0) + 1
    sec_rows = []
    for r in ball:
        side = None if r["cmd_sign"] is None else ("left" if r["cmd_sign"] > 0 else "right")
        L = need.get((r["bearing_deg"], round(r["aim_dy_m"], 2), side)) if side else None
        away = -1.0 if r["bearing_deg"] > 0 else 1.0
        if r["pre_launch_alarm"]:
            cat = "발사 전 헛경보로 미리 이동"
        elif r["t_alarm_s"] is None or (r["lead_s"] or 0) <= 0:
            cat = "경보 없음·충돌 뒤"
        elif not r["frontal"] and r["cmd_sign"] != away:
            cat = "방향 오류 (GF 쪽 판독)"
        elif r["frontal"] and r["aim_dy_m"] != 0 and math.copysign(1, r["aim_dy_m"]) == r["cmd_sign"]:
            cat = "방향 (정면 · 조준 쪽으로 이동)"
        elif L is None:
            cat = "필요 선행 모름"
        elif r["lead_s"] + 1e-9 < L:
            cat = "늦은 경보 (선행 < 운동학 필요 선행)"
        else:
            cat = "제때 경보 (선행 ≥ 필요 선행)"
        sec_rows.append({"block": r["block"], "env": r["env"], "bearing_deg": r["bearing_deg"], "aim_dy_m": r["aim_dy_m"],
                         "hit": r["hit_physical"], "category": cat, "lead_s": r["lead_s"], "needed_lead_s": L,
                         "t_arrive_minus_contact_s": (None if r["t_first_contact_s"] is None
                                                      else round(r["t_launch_s"] + flight - r["t_first_contact_s"], 3)),
                         "t_first_contact_s": r["t_first_contact_s"], "hit_body": r["hit_body"]})
    sec = {}
    for s in sec_rows:
        k = sec.setdefault(s["category"], {"hit": 0, "avoid": 0})
        k["hit" if s["hit"] else "avoid"] += 1
    contact_times = [s["t_arrive_minus_contact_s"] for s in sec_rows if s["hit"]]
    causes = {
        "registered_classification": {"counts": reg, "total": sum(reg.values()), "exclusive": True,
                                      "note": "[확실] f4_v3_plan.failure_cause는 공 하나에 이름 하나를 돌려준다(상호 배타). 합 70 = 피격 70"},
        "secondary_kinematic_classification": {
            "note": "[확실] 사후·탐색 분류. '필요 선행' = D440 ③ 운동학 모형(D435 R0clip 궤적 · USD 볼록 껍질)으로 그 공(방위·조준)과 **실제로 움직인 쪽**에서 잰 최소 선행. 사전등록 지표가 아니다",
            "by_category": sec, "rows": sec_rows},
        "contact_sensor_timing": {"arrival_minus_first_contact_s": {
            "min": min(contact_times), "max": max(contact_times),
            "median": sorted(contact_times)[len(contact_times) // 2], "n": len(contact_times)},
            "note": "[확실] 첫 물리 접촉 시각은 정책 스텝(20 ms) 해상도. 조준점 도착 전후 수십 ms 안"},
    }
    # ---------------------------------------------------- 운동 쪽 비대칭 -------- #
    motor = {}
    for aim in (0.0, 0.15):
        for lo, hi in ((0.0, 0.40), (0.40, 0.44), (0.44, 1.0)):
            for side, sel in (("from_left", lambda b: b > 0), ("from_right", lambda b: b < 0)):
                g = [r for r in ball if r["aim_m"] == aim and sel(r["bearing_deg"]) and r["lead_s"] is not None
                     and not r["pre_launch_alarm"] and not r["frontal"] and lo <= r["lead_s"] < hi]
                motor[f"aim{aim:.2f}_lead[{lo:.2f},{hi:.2f})_{side}"] = [sum(not r["hit_physical"] for r in g), len(g)]
    # ---------------------------------------------------- 4. 짝 비교 ---------- #
    paired = {}
    for aim in ("0.00", "0.15", "pooled"):
        A, B, ids = [], [], []
        for a in ([0.0, 0.15] if aim == "pooled" else [float(aim)]):
            dA = {r["env"]: r for r in ball if r["block"] == f"gf_A_{a:.2f}"}
            dB = {r["env"]: r for r in ball if r["block"] == f"gf_B_{a:.2f}"}
            for e in sorted(set(dA) & set(dB)):
                A.append(not dA[e]["hit_physical"])
                B.append(not dB[e]["hit_physical"])
                ids.append((a, e, (bool(dA[e]["pre_launch_alarm"]), bool(dB[e]["pre_launch_alarm"]))))
        base = paired_stats(A, B)
        # 민감도: 발사 전 헛경보로 미리 움직여 피한 공을 실패로 보거나 짝에서 뺀다
        Af = [a and not pre[0] for a, (_, _, pre) in zip(A, ids)]
        Bf = [b and not pre[1] for b, (_, _, pre) in zip(B, ids)]
        keep = [i for i, (_, _, pre) in enumerate(ids) if not any(pre)]
        paired[aim] = {"registered": base,
                       "sens_prelaunch_as_failure": paired_stats(Af, Bf),
                       "sens_prelaunch_pair_dropped": paired_stats([A[i] for i in keep], [B[i] for i in keep]),
                       "prelaunch_pairs": [(a, e, "A" if pre[0] else "B") for a, e, pre in ids if any(pre)]}
    # ---------------------------------------------------- 3. 비대칭 ---------- #
    mir = load("reports/d442/mirror_replay.json")["summary"]
    sides = load("reports/d442/gf_sides.json")
    asym = {
        "d441_lead_by_side": {s: sorted([r["lead_s"] for r in ball if (r["bearing_deg"] > 0) == (s == "from_left")
                                         and not r["frontal"] and r["lead_s"] is not None and not r["pre_launch_alarm"]])
                              [len([1 for r in ball if (r["bearing_deg"] > 0) == (s == "from_left") and not r["frontal"]
                                    and r["lead_s"] is not None and not r["pre_launch_alarm"]]) // 2]
                              for s in ("from_left", "from_right")},
        "mirror_replay_e1": {k: {x: v[x] for x in ("n", "orig_lead", "mirror_lead", "paired_mirror_minus_orig")}
                             for k, v in mir.items()},
        "gf_cells": {"column_sides": sides["sides"], "decoder_weights": sides["model"]["weights"],
                     "mean_window_counts_0_0.3s": sides["orig_mean_counts"],
                     "counterfactual_leads": sides["orig_leads"],
                     "recompute_matches_worker": [sides["orig_recompute_matches"], sides["mirror_recompute_matches"]]},
    }
    out = {"registered": "D442 (CPU 감사 · GPU 0)", "counts": counts, "causes": causes,
           "motor_given_lead": motor, "paired_A_vs_B": paired, "asymmetry": asym}
    commit = subprocess.check_output(["git", "rev-parse", "--short=8", "HEAD"], cwd=ROOT).decode().strip()
    body = json.dumps(out, ensure_ascii=False, indent=1, default=float)
    out = {"_provenance": {"source": "results/f4/f4_gf_closed_loop_d441.json · reports/d441/v3_main.json · reports/d442/*.json",
                           "script": "scripts/d442_audit.py · d442_mirror_replay.py · d442_gf_sides.py · d440_hit_geometry.py --bearings",
                           "run_id": "d442_cpu", "generating_commit_inferred": commit, "collected_at_commit": commit,
                           "collected_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                           "source_sha256": hashlib.sha256(body.encode()).hexdigest(),
                           "note": "[확실] D441 결과 파일은 바꾸지 않았다"}, **out}
    p = ROOT / "results/f4/f4_d441_audit_d442.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
    print(json.dumps({k: counts[k] for k in ("gf_ball_episodes", "no_dodge", "alarm_in_ball_episodes", "null_false_alarm", "avoid")}, ensure_ascii=False))
    print("등록 분류", reg, sum(reg.values()))
    print("2차 분류", json.dumps(sec, ensure_ascii=False))
    print("접촉 시각", causes["contact_sensor_timing"])
    print("운동", json.dumps(motor))
    for k, v in paired.items():
        for name, s in v.items():
            if isinstance(s, dict):
                print(k, name, {x: (round(s[x], 4) if isinstance(s[x], float) else s[x]) for x in ("pairs", "both_avoid", "A_only", "B_only", "both_hit", "diff_B_minus_A", "diff_ci95_bootstrap", "mcnemar_exact_p")})
        print(k, "prelaunch", v["prelaunch_pairs"])
    print("비대칭", asym["d441_lead_by_side"])


if __name__ == "__main__":
    main()

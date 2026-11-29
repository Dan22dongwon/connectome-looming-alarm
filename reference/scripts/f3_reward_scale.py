"""P3: 보상 항의 규모를 **계산으로** 확인한다 (학습 없이).

F-3 보상 초안(D90 1-3)은 ① 피격 회피 +1 ② 기울기 45° 넘어짐 −1 ③ 이동 벌점
`−c × ‖(vx, vy, yaw)‖₁` (매 스텝)이다. 세 항의 규모가 서로 맞는지, 그리고 공 없는
에피소드 비율이 전략 선택을 바꾸는지를 **측정된 회피율**로 따져 본다.

    python scripts/f3_reward_scale.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

#: 에피소드 구조(설계 1-4)에서 명령을 유지하는 시간: 선행 + 비행 + 관찰
MOVE_SECONDS = {"5": 0.6 + 0.80 + 0.6, "10": 0.6 + 0.40 + 0.6, "15": 0.4 + 0.27 + 0.6}
POLICY_HZ = 50.0


def movement_cost(coeff: float, command_l1: float, seconds: float,
                  policy_hz: float = POLICY_HZ) -> float:
    """에피소드 한 번의 이동 벌점 총액."""
    return float(coeff) * float(command_l1) * float(seconds) * float(policy_hz)


def break_even_coeff(gain: float, command_l1: float, seconds: float,
                     policy_hz: float = POLICY_HZ) -> float:
    """이동 벌점이 회피 이득과 같아지는 계수 - 이보다 크면 **가만히 있는 것이 이득**이다."""
    steps = float(seconds) * float(policy_hz)
    return float(gain) / (float(command_l1) * steps)


def expected_return(avoid_rate: float, fall_rate: float, coeff: float, command_l1: float,
                    move_seconds: float, null_ratio: float,
                    false_alarm_rate: float) -> dict:
    """전략 하나의 기대 보상 (공 있는 에피소드 / 없는 에피소드 / 합산)."""
    cost = movement_cost(coeff, command_l1, move_seconds)
    with_ball = float(avoid_rate) - float(fall_rate) - cost
    null = -float(false_alarm_rate) * cost
    total = (1 - float(null_ratio)) * with_ball + float(null_ratio) * null
    return {"with_ball": with_ball, "null": null, "total": total,
            "movement_cost": cost}


def information_value(gain: float, cost: float, null_ratio: float) -> dict:
    """감지기가 **얼마나 쓸모 있을 수 있나**: 완벽한 감지기 − "항상 피하기".

    공 없는 에피소드가 없으면(null_ratio = 0) 두 전략이 같아져 감지기의 가치가 0이 된다.
    """
    perfect = (1 - float(null_ratio)) * (float(gain) - float(cost))
    always = perfect + float(null_ratio) * (-float(cost))
    value = perfect - always
    return {"perfect_total": perfect, "always_dodge_total": always, "never_dodge_total": 0.0,
            "information_value": value,
            "share_of_perfect": (value / perfect) if perfect else None}


def main() -> int:
    from scripts import f1_logic as f1            # noqa: F401  (상수 확인용)

    judged = json.loads((PROJECT_ROOT / "reports" / "f1_main_lateral_judged.json")
                        .read_text(encoding="utf-8"))
    best = {}
    for row in judged["best_per_direction"]:
        key = f"{row['speed_m_s']:.0f}"
        if key not in best or row["avoid_with"] > best[key]["avoid_with"]:
            best[key] = row

    lines, table = [], []
    lines.append("## 1. 측정된 최선 회피율 (새 제어기, 방향별 최선 중 최대)")
    lines.append("| 속도 | 최선 조합 | 회피율 |")
    lines.append("|---|---|---|")
    for speed, row in sorted(best.items(), key=lambda kv: float(kv[0])):
        lines.append(f"| {speed} m/s | {row['action']} 선행 {row['lead_s']} s | "
                     f"{row['avoid_with']:.3f} |")

    lines.append("\n## 2. 이동 벌점 계수별 에피소드 비용 (전속 명령 ‖cmd‖₁ = 1)")
    lines.append("| 계수 c | 5 m/s (2.0 s) | 10 m/s (1.6 s) | 15 m/s (1.27 s) | 비고 |")
    lines.append("|---|---|---|---|---|")
    for coeff in (0.0005, 0.001, 0.002, 0.005, 0.02):
        costs = [movement_cost(coeff, 1.0, MOVE_SECONDS[s]) for s in ("5", "10", "15")]
        note = "**초안 값 - 회피 이득 +1을 넘는다**" if coeff == 0.02 else ""
        lines.append(f"| {coeff} | {costs[0]:.3f} | {costs[1]:.3f} | {costs[2]:.3f} | {note} |")
        table.append({"coeff": coeff, "cost_5": costs[0], "cost_10": costs[1],
                      "cost_15": costs[2]})

    gain10 = best["10"]["avoid_with"]
    be = break_even_coeff(gain10, 1.0, MOVE_SECONDS["10"])
    lines.append(f"\n## 3. 손익분기 계수 (주 조건 10 m/s, 회피 이득 {gain10:.3f})")
    lines.append(f"- **c > {be:.5f}**이면 가만히 있는 것이 이득이다 → 학습이 회피를 "
                 f"포기한다 `[확실: 계산]`")
    lines.append(f"- 초안 0.02는 그 **{0.02/be:.1f}배**다. 권고: **c = 0.002**"
                 f"(비용 {movement_cost(0.002, 1.0, MOVE_SECONDS['10']):.3f} = 이득의 "
                 f"{movement_cost(0.002, 1.0, MOVE_SECONDS['10'])/gain10*100:.0f} %)")

    lines.append("\n## 4. 공 없는 에피소드 비율 × 헛경보율의 효과 (c = 0.002, 10 m/s)")
    lines.append("| 공 없는 비율 | 헛경보율 | 기대 보상(합산) | 공 있는 쪽 | 공 없는 쪽 |")
    lines.append("|---|---|---|---|---|")
    rows = []
    for null_ratio in (0.2, 0.3, 0.5):
        for fa in (0.0, 0.2, 0.5):
            out = expected_return(gain10, 0.0, 0.002, 1.0, MOVE_SECONDS["10"],
                                  null_ratio, fa)
            lines.append(f"| {null_ratio} | {fa} | {out['total']:.4f} | "
                         f"{out['with_ball']:.4f} | {out['null']:.4f} |")
            rows.append({"null_ratio": null_ratio, "false_alarm_rate": fa, **out})

    cost10 = movement_cost(0.002, 1.0, MOVE_SECONDS["10"])
    lines.append("\n## 5. 감지기의 **정보가치** (c = 0.002, 10 m/s): 완벽한 감지기 − 항상 피하기")
    lines.append("| 공 없는 비율 | 완벽한 감지기 | 항상 피하기 | 안 피하기 | 정보가치 | 완벽 대비 |")
    lines.append("|---|---|---|---|---|---|")
    info = []
    for null_ratio in (0.0, 0.2, 0.3, 0.5, 0.7):
        iv = information_value(gain10, cost10, null_ratio)
        lines.append(f"| {null_ratio} | {iv['perfect_total']:.4f} | "
                     f"{iv['always_dodge_total']:.4f} | 0.0000 | "
                     f"{iv['information_value']:.4f} | "
                     f"{(iv['share_of_perfect'] or 0)*100:.0f} % |")
        info.append({"null_ratio": null_ratio, **iv})
    lines.append("\n공 없는 에피소드가 없으면 **감지기의 가치가 0**이다(항상 피하면 된다). "
                 "비율이 커질수록 감지기 품질이 결과를 가른다.")

    text = "\n".join(lines)
    (PROJECT_ROOT / "reports" / "f3_reward_scale.json").write_text(
        json.dumps({"stage": "f3_reward_scale", "best_avoid": best,
                    "movement_costs": table, "break_even_coeff_10ms": be,
                    "recommended_coeff": 0.002, "expected_returns": rows,
                    "move_seconds": MOVE_SECONDS, "policy_hz": POLICY_HZ},
                   indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

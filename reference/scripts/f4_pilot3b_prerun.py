r"""실행 전 검증 — 손 토크 상한 73.6 N·m이 타당한가 (D419 §2). **GPU를 쓰지 않는다.**

결론 `[확실]`: **타당하지 않다.** 등록된 73.6 N·m은 자르기가 켜졌음을 보이는 세
증거 가운데 하나인데, 두 가지를 빠뜨렸다.

**① 가동폭이 관절마다 다르다.** 73.6은 `40 × 1.84`인데 1.84 rad는 `four`·`six`·
`two`의 폭이다. `one_joint`은 **2.2 rad**(−1.0~1.2)이라 위치항만으로 **88.0 N·m**,
`three`·`five`는 2.14 rad이라 **85.6 N·m**이다. 곧 위치항 상한은 관절마다
**41.89~88.00 N·m**이고 73.6은 그 중간값일 뿐이다.

**② 감쇠항을 빼먹었다.** `τ = 강성 × (목표 − 실제) − 감쇠 × 속도`이고 손 묶음은
감쇠 10이다. `G1_CFG`는 `actuator_velocity_limit`을 **설정하지 않고**, USD의
`physxJoint:maxJointVelocity`는 3036.676 °/s = **53.0 rad/s**다. 그러면 감쇠항만으로
10 × 53.0 = **530 N·m**까지 갈 수 있고, 전체는 토크 상한 **300 N·m**에서 잘린다.
곧 **자르기는 손 토크의 최악값을 묶지 못한다** - 속도가 작을 때만 묶는다.

**이미 가진 자료가 이것을 보여준다** `[확실]`: D417의 R1 사슬 감사(자르기 **켜짐**)에서
결정론 동작점 `right_six_joint` **73.79 N·m**(위치항 상한 73.60)이고 확률 동작점
`left_one_joint` **88.39 N·m**(상한 88.00)·`right_one_joint` 88.25·`right_five_joint`
85.95다. **자르기가 켜져 있었는데도 73.6을 넘었다.**

**그래서 어떻게 하는가** `[확실]`:

- 등록된 73.6은 **그대로 둔다** - 결과를 보고 기준을 바꾸지 않는다 (지시서 §2).
- 자르기 ON 판정은 **velocity와 무관한 두 증거**로 한다: ① 자르기 뒤 손 목표
  초과량이 **정확히 0** ② 자르기 발생 비율 > 0.5. 둘 다 등록되어 있고 직접적이다.
- 토크는 **관절별 위치항 상한 + 감쇠 몫**과 견주어 보고한다. 73.6 하나로 판정하지 않는다.

쓰는 법:

    env -u PYTHONPATH .venv/bin/python scripts/f4_pilot3b_prerun.py --write
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts import f4_control_chain as cc            # noqa: E402
from scripts import f4_joint_limits as jl             # noqa: E402

OUT = PROJECT_ROOT / "reports" / "f4" / "f4_pilot3b_prerun.json"
REGISTRATION = PROJECT_ROOT / "reports" / "f4" / "f4_pilot3b_registration.json"
#: `[확실]` USD의 `physxJoint:maxJointVelocity` (37관절 모두 같다).
USD_MAX_JOINT_VELOCITY_DEG_S = 3036.67626953125
#: `[확실]` `G1_CFG`는 `actuator_velocity_limit`을 설정하지 않는다.
ACTUATOR_VELOCITY_LIMIT_SET = False


def torque_bounds() -> dict:
    """관절별 토크 상한을 항별로 쪼갠다."""
    limits = jl.load()
    vel_rad_s = math.radians(USD_MAX_JOINT_VELOCITY_DEG_S)
    rows = []
    for row in limits["joints"]:
        name = row["name"]
        if not jl.is_hand(name):
            continue
        stiffness, damping, effort = cc.gains(name)
        width = row["upper_rad_f32"] - row["lower_rad_f32"]
        position_term = stiffness * width
        damping_term = damping * vel_rad_s
        rows.append({
            "name": name,
            "range_rad": round(width, 6),
            "stiffness": stiffness, "damping": damping,
            "effort_limit_nm": effort,
            "position_term_max_nm": round(position_term, 3),
            "damping_term_max_nm": round(damping_term, 1),
            "analytic_max_nm": round(min(effort, position_term + damping_term), 2),
        })
    rows.sort(key=lambda r: -r["position_term_max_nm"])
    return {
        "max_joint_velocity_deg_s": USD_MAX_JOINT_VELOCITY_DEG_S,
        "max_joint_velocity_rad_s": round(vel_rad_s, 4),
        "actuator_velocity_limit_set": ACTUATOR_VELOCITY_LIMIT_SET,
        "per_joint": rows,
        "position_term_min_nm": min(r["position_term_max_nm"] for r in rows),
        "position_term_max_nm": max(r["position_term_max_nm"] for r in rows),
        "damping_term_max_nm": rows[0]["damping_term_max_nm"],
        "analytic_worst_case_nm": max(r["analytic_max_nm"] for r in rows),
    }


def measured_counterexamples() -> dict:
    """이미 가진 측정에서 73.6을 넘은 자리. **자르기가 켜져 있던 측정**이다."""
    path = PROJECT_ROOT / "reports" / "f4_clip_audit_R1_s20261119.json"
    if not path.is_file():
        return {"available": False}
    data = json.loads(path.read_text(encoding="utf-8"))
    bounds = {r["name"]: r["position_term_max_nm"]
              for r in torque_bounds()["per_joint"]}
    out = {"available": True,
           "source": str(path.relative_to(PROJECT_ROOT)),
           "clip_applied": data["setup"]["clip_applied"], "by_mode": {}}
    for mode, block in data["modes"].items():
        rows = [r for r in block["per_joint"] if r["group"] == "hand"]
        rows.sort(key=lambda r: -r["torque_abs_max_nm"])
        out["by_mode"][mode] = [
            {"name": r["name"],
             "measured_nm": r["torque_abs_max_nm"],
             "position_term_max_nm": bounds[r["name"]],
             "over_registered_73p6": r["torque_abs_max_nm"] > 73.6,
             "over_position_term": round(
                 r["torque_abs_max_nm"] - bounds[r["name"]], 3)}
            for r in rows[:3]]
    return out


def build() -> dict:
    bounds = torque_bounds()
    measured = measured_counterexamples()
    registered = None
    if REGISTRATION.is_file():
        registered = json.loads(REGISTRATION.read_text(encoding="utf-8"))[
            "clip_evidence_rules"]
    over = []
    if measured.get("available"):
        for mode, rows in measured["by_mode"].items():
            over += [f"{mode}/{r['name']}={r['measured_nm']} N·m"
                     for r in rows if r["over_registered_73p6"]]
    return {
        "stage": "f4_pilot3b_prerun",
        "registered": "D419 §2 (실행 전 검증 - GPU를 쓰지 않았다)",
        "question": "등록한 손 토크 상한 73.6 N·m이 PD 감쇠항까지 고려해 타당한가",
        "verdict": "타당하지 않다",
        "reasons": [
            ("① 가동폭이 관절마다 다르다. 73.6 = 40 × 1.84는 `four`·`six`·`two`의 "
             f"폭이고, `one_joint`은 2.2 rad이라 위치항만 "
             f"{bounds['position_term_max_nm']:.1f} N·m이다. 위치항 상한은 관절마다 "
             f"{bounds['position_term_min_nm']:.2f}~{bounds['position_term_max_nm']:.2f} N·m다"),
            ("② 감쇠항을 빼먹었다. `τ = 40 × 오차 − 10 × 속도`이고 "
             f"`actuator_velocity_limit`이 설정되지 않아 USD의 "
             f"{bounds['max_joint_velocity_deg_s']:.1f} °/s = "
             f"{bounds['max_joint_velocity_rad_s']:.1f} rad/s가 상한이다. 감쇠항만 "
             f"{bounds['damping_term_max_nm']:.0f} N·m까지 가고 전체는 토크 상한 "
             f"300 N·m에서 잘린다 - **자르기는 손 토크의 최악값을 묶지 못한다**"),
        ],
        "torque_bounds": bounds,
        "measured_counterexamples": measured,
        "registered_rules": registered,
        "already_violated_by_existing_data": over,
        "action": [
            "등록된 73.6은 **그대로 둔다** - 결과를 보고 기준을 바꾸지 않는다",
            ("자르기 ON 판정은 속도와 무관한 두 증거로 한다: ① 자르기 뒤 손 목표 "
             "초과량이 **정확히 0** ② 자르기 발생 비율 > 0.5. 둘 다 등록되어 있다"),
            "토크는 **관절별 위치항 상한 + 감쇠 몫**과 견주어 보고한다",
        ],
        "note": ("[확실] 이 검증은 기록과 설정만 읽었다 - 시뮬레이터도 GPU도 쓰지 "
                 "않았고 아무 평가도 돌리지 않았다. 등록 파일은 바꾸지 않았다"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args(argv)
    payload = build()
    b = payload["torque_bounds"]

    print(f"물음: {payload['question']}\n판정: **{payload['verdict']}**\n")
    print(f"{'관절':20} {'가동폭':>9} {'위치항 상한':>11} {'감쇠항 상한':>11} "
          f"{'해석상 최악':>11}")
    for row in b["per_joint"]:
        print(f"{row['name']:20} {row['range_rad']:9.4f} "
              f"{row['position_term_max_nm']:11.2f} "
              f"{row['damping_term_max_nm']:11.1f} {row['analytic_max_nm']:11.2f}")
    print(f"\n위치항 상한 범위 {b['position_term_min_nm']:.2f}~"
          f"{b['position_term_max_nm']:.2f} N·m (등록값 73.6은 그 중간이다)")
    print(f"속도 상한 {b['max_joint_velocity_deg_s']:.1f} °/s = "
          f"{b['max_joint_velocity_rad_s']:.1f} rad/s · "
          f"`actuator_velocity_limit` 설정됨 {b['actuator_velocity_limit_set']}")
    print(f"감쇠항만으로 {b['damping_term_max_nm']:.0f} N·m → 해석상 최악 "
          f"{b['analytic_worst_case_nm']:.0f} N·m (토크 상한에서 잘린다)")
    m = payload["measured_counterexamples"]
    if m.get("available"):
        print(f"\n이미 가진 측정 ({m['source']} · 자르기 "
              f"{m['clip_applied']}):")
        for mode, rows in m["by_mode"].items():
            cells = " · ".join(
                f"{r['name']}={r['measured_nm']:.2f}"
                f"(상한 {r['position_term_max_nm']:.2f})" for r in rows)
            print(f"  [{mode}] {cells}")
        print(f"  73.6을 넘은 자리: {payload['already_violated_by_existing_data']}")
    print("\n할 일:")
    for line in payload["action"]:
        print(f"  - {line}")
    if args.write:
        OUT.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                       encoding="utf-8")
        print(f"\n[f4] -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

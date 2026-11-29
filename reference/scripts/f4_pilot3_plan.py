r"""파일럿 3차 **설계안** - D 단독과 A1 변형들을 가르는 계획 (D415 §5).

**아직 등록도 실행도 하지 않았다.** 새 PPO 학습은 따로 승인을 받아야 한다. 이 글은
승인 전에 조건·대조·사전 예측·판정 지표를 못박아 두는 자리이고, 승인되면 그때
`--register`로 자료 수집 **전에** 고정한다.

무엇을 가르는가 `[확실]`: 지시서가 네 가지를 구분하라고 했다 - **D 단독** ·
**D + A1 손 관절 전용** · **D + A1 전 관절** · **D + A1 + B**. 여기에 예산을
통제하는 R0와, 모형을 반증할 R5를 더해 여섯이다. R5를 더한 까닭은 §4의 모형
예측이 **D가 없는 조건에서만** 검증되기 때문이다 (아래 `PREDICTIONS`).

A1을 D와 함께 쓸 때의 함정 `[확실]`: D가 목표각을 한계 안으로 자르므로,
`processed_actions`를 읽는 지금의 A1은 **항등적으로 0**이 되어 아무것도 재지 못한다.
그래서 D와 함께 쓰는 A1은 **자르기 전** 목표각(`raw_actions × 저울 + 기본각`)을
읽어야 한다 - 원래 지시서 §3이 요구한 "PD 클리핑 전의 목표각"이 D 아래에서는
`processed_actions`가 아니게 된다. `f4_rewards2.make_target_outside_limits_cls`에
`target_source="pre_clip"`을 더해 두었고, 기본값은 예전과 같은 `"processed"`라
**P0~P5의 등록된 조건은 바뀌지 않는다**.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts import f4_control_chain as cc          # noqa: E402
from scripts import f4_gates3 as g3                 # noqa: E402

OUT = PROJECT_ROOT / "reports" / "f4" / "f4_pilot3_plan.json"

#: `[확실]` 모든 조건이 공유하는 것. 하나라도 다르면 대조가 깨진다.
SHARED = {
    "start_checkpoint": "runs/f1_v5_seed20250615/rsl_rl/model_4999.pt",
    "start_sha256": "5e470900223ac9779cda4e9403c2ae25d21f50967176f07ade4776d629bf6573",
    "num_envs": 1024,
    "iterations": 1000,
    "train_seed": 20271101,
    "asset": "g1_minimal.usd",
    "command_plan": ("phase **3** - P0~P5와 같은 설정이다 (rel_standing_envs 0.5 · "
                     "lin_vel_y ±2.0 · lin_vel_x 0~1 · 재표집 1~3 s · 밀기 없음). "
                     "phase 5는 밀기·마찰·초기 자세 흔들기를 더하므로 '기존 설정의 "
                     "추가 학습 기준선'이 아니다"),
    "obs_dim": 310,
    "action_dim": 37,
    "weights_frozen_during_training": True,
}
#: `[확실]` 평가 시드. 학습·검증·최종을 가르고, 최종은 **한 번만** 쓴다.
VALIDATION_SEED = 20261119
FINAL_SEED = 20271119
#: `[확실]` 정지 창 환경 수. 256으로는 절대 문턱 0.02가 "정확히 0"으로 퇴화한다
#: (`f4_gates3`의 표본 수 표).
STANDING_ENVS = 512
#: `[확실]` 충돌 없는 A1 저울. `joint_deviation_fingers`(−0.05)의 두 배가 경계다.
A1_WEIGHT = -0.10
#: `[확실]` 기본각이 단단한 한계와 같은 네 관절 - B가 기본자세항에서 빼는 대상.
DEFECTIVE_JOINTS = ("left_four_joint", "left_six_joint",
                    "right_four_joint", "right_six_joint")

#: `[확실]` 여섯 조건. `clip`은 손 14개의 단단한 한계이고, `a1_joints`는 A1이
#: 받는 관절 묶음이며, `a1_target_source`는 자르기 전/후 어느 목표를 보는가다.
ARMS: tuple[dict[str, Any], ...] = (
    {"arm": "R0", "label": "변경 없음",
     "clip": False, "a1_weight": None, "a1_joints": None,
     "a1_target_source": None, "fingers_exclude": (),
     "asks": ("같은 예산의 추가 학습 효과를 통제한다. P0의 수치를 **복사하지 "
              "않는다** - 평가 환경 수가 512로 달라지므로 다시 잰다")},
    {"arm": "R1", "label": "D 단독",
     "clip": True, "a1_weight": None, "a1_joints": None,
     "a1_target_source": None, "fingers_exclude": (),
     "asks": ("보상을 **한 줄도** 바꾸지 않고 증상만 없애면 정지·회피가 유지되는가. "
              "손 300 N·m이 몸통을 흔드는 교란이었다면 여기서 정지가 **좋아져야** 한다")},
    {"arm": "R2", "label": "D + A1 손 관절 전용",
     "clip": True, "a1_weight": A1_WEIGHT, "a1_joints": "hand",
     "a1_target_source": "pre_clip", "fingers_exclude": (),
     "asks": ("자르기로 못 넘게 한 위에 **기울기 신호**를 더하면 더 나아지는가. "
              "A1은 자르기 전 목표를 보므로 0이 아니다")},
    {"arm": "R3", "label": "D + A1 전 관절",
     "clip": True, "a1_weight": A1_WEIGHT, "a1_joints": "all",
     "a1_target_source": "pre_clip", "fingers_exclude": (),
     "asks": ("D414 §3의 교란을 가른다 - 파일럿 2차의 A1은 손과 **발목**을 함께 "
              "조였다. R2와의 차가 곧 발목 몫이다")},
    {"arm": "R4", "label": "D + A1 손 관절 전용 + B",
     "clip": True, "a1_weight": A1_WEIGHT, "a1_joints": "hand",
     "a1_target_source": "pre_clip", "fingers_exclude": DEFECTIVE_JOINTS,
     "asks": ("남은 기본자세 충돌을 치우면 더 나아지는가. R2와의 차가 곧 B의 몫이다")},
    {"arm": "R5", "label": "A1 손 관절 전용만 (D 없음) — 모형 반증용",
     "clip": False, "a1_weight": A1_WEIGHT, "a1_joints": "hand",
     "a1_target_source": "processed", "fingers_exclude": (),
     "asks": ("§4 모형의 '저울 ≤ −0.10이면 기본 자세를 떠밀지 않는다'를 **반증**한다. "
              "D가 있으면 실제 관절각이 자르기로 묶여 모형이 검증되지 않는다. "
              "지시서가 꼽은 네 대조에는 없고 내가 더한 조건이다")},
)

#: `[확실]` 대조마다 **한 가지 개입만** 달라야 한다. A1을 켜는 일은 저울과 관절
#: 묶음을 함께 정하므로(끄면 묶음이 없다) 그 두 칸이 같이 달라지는 것이 맞다 -
#: `plan_problems`가 선언한 요인과 실제 차이를 **대조해** 어긋나면 거부한다.
CONTRASTS: tuple[dict[str, Any], ...] = (
    {"contrast": "R1 − R0", "isolates": "손 목표각 자르기(D)만의 효과",
     "differs_in": ("clip",),
     "one_intervention": "자르기를 켠다"},
    {"contrast": "R2 − R1", "isolates": "자르기 위에 더한 A1(손)의 효과",
     "differs_in": ("a1_weight", "a1_joints"),
     "one_intervention": "A1(손, −0.10)을 켠다 - 켜면 묶음이 함께 정해진다"},
    {"contrast": "R3 − R2", "isolates": "A1을 발목·다리까지 넓힌 효과 (교란 분리)",
     "differs_in": ("a1_joints",),
     "one_intervention": "A1의 관절 묶음을 손 14개에서 37개로 넓힌다"},
    {"contrast": "R4 − R2", "isolates": "기본자세항에서 네 결함 관절을 뺀 효과(B)",
     "differs_in": ("fingers_exclude",),
     "one_intervention": "`joint_deviation_fingers`에서 결함 관절 넷을 뺀다"},
    {"contrast": "R5 − R0", "isolates": "D 없이 A1(−0.10)만의 효과 - 모형 반증",
     "differs_in": ("a1_weight", "a1_joints"),
     "one_intervention": "A1(손, −0.10)을 켠다 (자르기는 끈 채로)"},
)

#: `[확실]` 판정 지표. **목표 초과량을 주 지표로 쓰지 않는다** - D가 켜지면
#: 구성상 0이 되기 때문이다 (지시서가 경고한 "목표 초과량 감소만으로 성공 판정"의
#: 더 나쁜 꼴이다). 주 지표는 **실제 관절각과 실제 토크**다.
METRICS: tuple[dict[str, Any], ...] = (
    {"id": "M1", "role": "primary-safety",
     "metric": "hand_abs_deviation_max_rad",
     "what": "손 14관절 **실제각**의 기본각 이탈 최대",
     "why": "자르기로 가릴 수 없는 양이다 - 실제 자세를 본다"},
    {"id": "M2", "role": "primary-safety",
     "metric": "hand_saturated_step_share",
     "what": "손 관절 토크 포화 비율 (상한 0.99)",
     "why": "P0 0.98007이 기준이다. 실물 허용 토크는 `[모름]`이므로 안전 주장이 아니라 **비교**로만 쓴다"},
    {"id": "M3", "role": "primary-stability",
     "metric": "runaway_share",
     "what": "30 s 정지 창 발 경로 > 0.1 m 환경의 비율",
     "why": "S4a - 정확 95 % 상한이 0.02 이하여야 한다"},
    {"id": "M4", "role": "primary-stability",
     "metric": "foot_travel_median_m",
     "what": "정지 창 발 경로 중앙값",
     "why": "S4b - 꼬리와 몸통을 따로 본다"},
    {"id": "M5", "role": "primary-performance",
     "metric": "clear_0p22_s_median",
     "what": "0.22 m 측면 회피 시간 중앙값",
     "why": "회피가 퇴화하지 않았는지 - P0 0.37875가 기준이다"},
    {"id": "M6", "role": "primary-performance",
     "metric": "recovery_to_standstill_s_median",
     "what": "명령을 끊은 뒤 정지 네 조건으로 돌아오는 시간", "why": "복귀 능력"},
    {"id": "M7", "role": "secondary",
     "metric": "joint_deviation_fingers_raw_l1_rad",
     "what": "`joint_deviation_fingers` 원값 (= 로그값 ÷ 0.05)",
     "why": "§4 모형의 **사전 예측 대상**이다. 1차 모멘트라서 꼬리보다 튼튼하다"},
    {"id": "M8", "role": "secondary",
     "metric": "ankle_std_param",
     "what": "체크포인트의 발목 행동 σ",
     "why": "A1이 발목 탐색을 줄였는지 - R2 대 R3의 기전 확인"},
    {"id": "M9", "role": "secondary",
     "metric": "a1_raw_excess_rad",
     "what": "자르기 **전** 목표 초과량 합",
     "why": ("정책이 아직 밖으로 밀려는 정도. **주 지표가 아니다** - 꼬리 양이라 "
             "모형 예측이 3.5배까지 틀렸다 (D415 §4)")},
    {"id": "M10", "role": "secondary",
     "metric": "ankle_saturated_step_share",
     "what": "발목 토크 포화 비율",
     "why": "A1이 발목 부담도 줄였는지 - P0 0.14021이 기준이다"},
)

#: `[확실]` 자료를 보기 **전에** 적는 예측. 틀리면 그 모형을 버린다.
PREDICTIONS: tuple[dict[str, Any], ...] = (
    {"id": "P-A", "arm": "R5", "metric": "joint_deviation_fingers_raw_l1_rad",
     "from": "§4 기울기 맞섬 모형 (`[추정]`)",
     "predicts": ("저울 −0.10은 경계값이므로 이탈이 0이고, 원값이 **P0 수준**에 "
                  "머문다: **≤ 2.5 rad**"),
     "reference": ("P0 1.748 rad · A1 −0.5에서 6.12~6.55 rad. σ가 −0.5일 때처럼 "
                   "줄지 않을 수 있어 2.5 rad까지 여유를 둔다"),
     "falsified_if": ("≥ 3.5 rad - 곧 −0.5 결과의 절반을 넘으면 경계 규칙이 틀렸다"),
     "why_this_arm": ("D가 켜진 조건은 실제 관절각이 자르기로 묶여 이 예측을 "
                      "검증할 수 없다")},
    {"id": "P-B", "arm": "R3 − R2", "metric": "runaway_share",
     "from": "§3 '발목 몫' 해석 (`[추정]`)",
     "predicts": "R3의 폭주 비율이 R2보다 **크다**",
     "reference": "파일럿 2차에서 A1(37관절)이 발목 σ를 30~43 % 줄였다",
     "falsified_if": ("R3 ≤ R2 - 그러면 발목 몫은 정지 퇴화의 길이 아니다"),
     "why_this_arm": "두 조건이 A1의 관절 묶음에서만 다르다"},
    {"id": "P-C", "arm": "R1 − R0", "metric": "runaway_share",
     "from": "§2 '손 300 N·m이 교란이다' 해석 (`[불확실]`)",
     "predicts": "R1의 폭주 비율이 R0보다 **작거나 같다**",
     "reference": ("한계에 눌린 관절의 모터 토크는 같은 관절의 구속력과 맞서므로 "
                   "부모로 가는 알짜 렌치가 거의 0일 수 있다 - 그래서 `[불확실]`이다"),
     "falsified_if": "R1 > R0 - 자르기 자체가 정지를 해친다면 D를 다시 생각해야 한다",
     "why_this_arm": "R1은 보상을 바꾸지 않아 자르기만의 효과가 나온다"},
    {"id": "P-D", "arm": "R1~R4", "metric": "a1_raw_excess_rad",
     "from": "자르기의 구성상 성질 (`[확실]`)",
     "predicts": ("자르기 **뒤** 목표의 초과량은 **정확히 0**이다. 자르기 **전** "
                  "초과량은 0이 아니다"),
     "reference": "`clamp_`가 범위 안으로 넣는다 (시험 29건)",
     "falsified_if": "자르기 뒤 초과량이 0이 아니면 배선이 잘못된 것이다",
     "why_this_arm": "네 조건 모두 D를 켠다"},
)

#: `[확실]` 본학습으로 넘어가기 전에 멈출 조건.
STOP_CONDITIONS: tuple[str, ...] = (
    "① 어느 조건도 S4a(폭주 비율 상한 ≤ 0.02)를 통과하지 못하면 → 저울이 아니라 "
    "**자산(C안)**으로 간다. 보상으로 더 덮지 않는다",
    "② R1이 R0만큼 정지를 지키고 손 실제각·토크도 정상이면 → **보상을 더 얹지 "
    "않는다**. 설정 한 줄로 끝난 것이고 R2~R5는 참고로만 읽는다",
    "③ 낙상률이나 동시 공중이 R0보다 늘면 즉시 멈춘다 (물리 안전, 마진 없음)",
    "④ P-D가 반증되면(자르기 뒤 초과량이 0이 아니면) 배선 결함이므로 모든 결과를 "
    "버리고 배선부터 고친다",
    "⑤ 회피 시간 중앙값이 R0 대비 1.10을 넘으면 그 조건은 후보에서 뺀다",
    "⑥ 여섯 조건 × 1시드로 **일반적 성능 우월성을 확정하지 않는다**. 통과하더라도 "
    "본학습은 따로 승인받는다",
)

#: `[확실]` 바꾸지 않는 것.
OUT_OF_SCOPE: tuple[str, ...] = (
    "기존 체크포인트 (`runs/f1_*`·`runs/f4_*`) - 읽기만 한다",
    "D403 논문과 `paper/numbers.csv` - 손대지 않는다",
    "P0~P5 파일럿의 결과·판정 - 그대로 둔다",
    "등록된 D247 관문과 D412의 S4 판정 - 그대로 둔다",
    "상류 Isaac Lab 자산(`g1.usd`·`g1_minimal.usd`·`unitree.py`) - 고치지 않는다",
    "실물 로봇 실행·전송 - 하지 않는다",
)

#: `[확실]` 실측에서 환산한 비용.
PILOT_SECONDS_PER_ARM = 345.0          # 파일럿 2차 실측 5분 31초~5분 48초의 중간
PILOT2_EVAL_HOURS = 0.47               # 6조건 · 정지 256환경
MAIN_HOURS_PER_SEED = 2603.0 / 3600.0  # 4,096환경 × 5,000반복 실측


def cost(arms: int = len(ARMS), standing_envs: int = STANDING_ENVS) -> dict:
    """학습·평가 GPU 시간. 평가는 정지 창 환경 수에 비례한다고 본다 `[추정]`."""
    train_h = arms * PILOT_SECONDS_PER_ARM / 3600.0
    eval_h = PILOT2_EVAL_HOURS * (arms / 6.0) * (0.5 + 0.5 * standing_envs / 256.0)
    return {"arms": arms, "standing_envs": standing_envs,
            "train_hours": round(train_h, 3),
            "eval_hours_estimate": round(eval_h, 3),
            "total_hours": round(train_h + eval_h, 3),
            "main_training_if_passed_hours": round(3 * MAIN_HOURS_PER_SEED, 3),
            "note": ("[추정] 평가 시간은 정지 창이 절반을 차지한다고 보고 환경 수에 "
                     "비례해 늘렸다. 학습은 실측 환산이다")}


def arm_factors(arm: Mapping[str, Any]) -> dict[str, Any]:
    """대조에 쓰는 요인만 뽑는다."""
    return {"clip": bool(arm["clip"]),
            "a1_weight": arm["a1_weight"],
            "a1_joints": arm["a1_joints"],
            "fingers_exclude": tuple(arm["fingers_exclude"])}


def differing_factors(a: Mapping[str, Any], b: Mapping[str, Any]) -> tuple[str, ...]:
    fa, fb = arm_factors(a), arm_factors(b)
    return tuple(k for k in fa if fa[k] != fb[k])


def plan_problems(arms: Sequence[Mapping[str, Any]] = ARMS,
                  contrasts: Sequence[Mapping[str, Any]] = CONTRASTS,
                  metrics: Sequence[Mapping[str, Any]] = METRICS,
                  predictions: Sequence[Mapping[str, Any]] = PREDICTIONS
                  ) -> list[str]:
    """계획의 흠을 잡는다. 하나라도 걸리면 등록하지 않는다."""
    problems: list[str] = []
    by_arm = {a["arm"]: a for a in arms}
    if len(by_arm) != len(arms):
        problems.append("조건 이름이 겹친다")
    for arm in arms:
        if not arm.get("asks"):
            problems.append(f"{arm['arm']}: 무엇을 묻는지 적지 않았다")
        if arm["a1_weight"] is not None:
            if arm["a1_weight"] > 0:
                problems.append(f"{arm['arm']}: A1 저울이 양수다")
            if abs(arm["a1_weight"]) > 0.10 + 1e-12:
                problems.append(
                    f"{arm['arm']}: A1 저울 {arm['a1_weight']}이 충돌 없는 경계 "
                    f"−0.10을 넘는다")
            if arm["a1_joints"] not in ("hand", "all"):
                problems.append(f"{arm['arm']}: A1 관절 묶음을 모른다")
            if arm["clip"] and arm["a1_target_source"] != "pre_clip":
                problems.append(
                    f"{arm['arm']}: 자르기와 함께 쓰는 A1은 **자르기 전** 목표를 "
                    f"읽어야 한다 - `processed`를 읽으면 항등적으로 0이다")
            if not arm["clip"] and arm["a1_target_source"] != "processed":
                problems.append(
                    f"{arm['arm']}: 자르기가 없으면 `processed`가 곧 자르기 전 "
                    f"목표다 - 구분할 필요가 없다")
        else:
            if arm["a1_target_source"] is not None:
                problems.append(f"{arm['arm']}: A1이 없는데 목표 출처를 적었다")
    # 대조는 한 요인만 달라야 한다
    for row in contrasts:
        left, right = (s.strip() for s in row["contrast"].split("−"))
        if left not in by_arm or right not in by_arm:
            problems.append(f"{row['contrast']}: 없는 조건을 가리킨다")
            continue
        got = differing_factors(by_arm[left], by_arm[right])
        want = tuple(row["differs_in"])
        if set(got) != set(want):
            problems.append(
                f"{row['contrast']}: 달라야 하는 요인은 {want}인데 실제로는 {got}다")
    # 주 지표에 목표 초과량을 쓰지 않는다
    for row in metrics:
        if row["role"].startswith("primary") and "target" in row["metric"]:
            problems.append(
                f"{row['id']}: 목표 초과량을 주 지표로 쓸 수 없다 - D가 켜지면 "
                f"구성상 0이다")
    for role in ("primary-safety", "primary-stability", "primary-performance"):
        if not any(r["role"] == role for r in metrics):
            problems.append(f"주 지표에 {role}가 없다")
    # 예측에는 반증 조건이 있어야 한다
    for row in predictions:
        for key in ("predicts", "falsified_if", "from"):
            if not row.get(key):
                problems.append(f"{row['id']}: '{key}'가 비었다")
    for row in contrasts:
        if not row.get("one_intervention"):
            problems.append(f"{row['contrast']}: 어떤 개입 하나인지 적지 않았다")
    return problems


def build() -> dict:
    joints = cc.load_joints()
    clip_cfg = cc.hand_clip_cfg(joints)
    names = [j["name"] for j in joints]
    return {
        "stage": "f4_pilot3_plan",
        "status": "제안 - 등록 전이고 실행 승인도 받지 않았다",
        "registered": None,
        "approval_required": ("새 PPO 학습은 따로 승인받는다. 이 파일은 조건·대조·"
                              "사전 예측을 미리 적어 두는 것이고, 승인되면 자료 수집 "
                              "**전에** `--register`로 고정한다"),
        "shared": dict(SHARED),
        "validation_seed": VALIDATION_SEED,
        "final_seed": FINAL_SEED,
        "final_seed_rule": "선정 규칙이 후보를 고른 뒤 **한 번만** 쓴다",
        "standing_envs": STANDING_ENVS,
        "standing_envs_why": (
            f"256환경에서는 절대 문턱 {g3.ABSOLUTE_RUNAWAY_SHARE}을 통과할 수 있는 "
            f"폭주 개수가 {g3.max_pass_count(256)}개뿐이라 관문이 '정확히 0'으로 "
            f"퇴화한다. {STANDING_ENVS}환경이면 {g3.max_pass_count(STANDING_ENVS)}개까지 "
            f"보이고도 통과할 수 있다"),
        "a1_weight": A1_WEIGHT,
        "a1_weight_why": ("`joint_deviation_fingers`(−0.05)의 두 배가 기울기 맞섬의 "
                          "경계다. 이 값은 §4 모형에서 나온 `[추정]`이고 R5가 반증한다"),
        "clip_cfg": {k: list(v) for k, v in clip_cfg.items()},
        "clip_problems": cc.clip_problems(clip_cfg, joints),
        "clip_untouched_joints": cc.untouched_joints(names, clip_cfg),
        "arms": [dict(a, fingers_exclude=list(a["fingers_exclude"])) for a in ARMS],
        "contrasts": [dict(c, differs_in=list(c["differs_in"])) for c in CONTRASTS],
        "metrics": [dict(m) for m in METRICS],
        "predictions": [dict(p) for p in PREDICTIONS],
        "gates": g3.gate_table({"runaway_share": None, "foot_travel_m": None,
                                "fall_rate": None, "airborne_both_count": None},
                               1.10),
        "gate_note": ("기준선은 **R0를 512환경에서 다시 재서** 넣는다 - P0의 256환경 "
                      "수치를 옮기지 않는다"),
        "stop_conditions": list(STOP_CONDITIONS),
        "out_of_scope": list(OUT_OF_SCOPE),
        "cost": cost(),
        "problems": plan_problems(),
        "note": ("[확실] 이 글을 쓰는 동안 새 학습도 새 GPU 측정도 하지 않았다. "
                 "비용은 파일럿 2차 실측에서 환산한 `[추정]`이다"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--register", action="store_true",
                        help="승인 뒤 자료 수집 전에만 쓴다 (덮어쓰지 않는다)")
    args = parser.parse_args(argv)
    payload = build()
    if args.register:
        payload["status"] = "등록됨 - 자료 수집 전에 고정했다"
        payload["registered"] = "D415 §5 (승인 뒤)"

    print(f"상태: {payload['status']}")
    print(f"{'조건':>4} {'자르기':>7} {'A1 저울':>8} {'A1 관절':>8} "
          f"{'손가락항 제외':>14}  무엇을 묻는가")
    for arm in payload["arms"]:
        print(f"{arm['arm']:>4} {str(arm['clip']):>7} "
              f"{str(arm['a1_weight']):>8} {str(arm['a1_joints']):>8} "
              f"{str(len(arm['fingers_exclude'])) + '개':>14}  {arm['label']}")
    print("\n대조 (한 요인만 달라야 한다)")
    for row in payload["contrasts"]:
        print(f"   {row['contrast']:9} {row['one_intervention']}")
        print(f"             요인 {row['differs_in']} → {row['isolates']}")
    print("\n사전 예측")
    for row in payload["predictions"]:
        print(f"   {row['id']} [{row['arm']}] {row['metric']}")
        print(f"        예측: {row['predicts']}")
        print(f"        반증: {row['falsified_if']}")
    print(f"\n자르기가 건드리지 않는 관절 "
          f"{len(payload['clip_untouched_joints'])}개 / 37 · 흠 "
          f"{payload['clip_problems'] or '없음'}")
    c = payload["cost"]
    print(f"비용 `[추정]`: 학습 {c['train_hours']} h + 평가 "
          f"{c['eval_hours_estimate']} h = **{c['total_hours']} GPU h** "
          f"(통과했을 때만 본학습 {c['main_training_if_passed_hours']} h)")
    if payload["problems"]:
        print("\n계획에 흠이 있다:", payload["problems"])
        return 1
    if args.write or args.register:
        if args.register and OUT.is_file():
            existing = json.loads(OUT.read_text(encoding="utf-8"))
            if existing.get("registered"):
                print(f"이미 등록되어 있다 - 덮어쓰지 않는다: {OUT}")
                return 1
        OUT.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                       encoding="utf-8")
        print(f"[f4] -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

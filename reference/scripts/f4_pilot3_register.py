r"""파일럿 3차 **사전등록** (D416 §1). 자료를 모으기 **전에** 돌리고 커밋한다.

왜 먼저 쓰는가 `[확실]`: 지시서 §1이 "결과 확인 전에 확정"하라고 꼽은 여덟 가지를
한 파일에 박아 두고, 학습 스크립트가 **이 파일을 읽어** 조건을 세운다. 손으로 적은
값과 돌아간 값이 갈라질 수 없게 하는 장치다. 이미 등록된 파일은 **덮지 않는다**.

단계 승인 `[확실]`: R0·R1을 먼저 돌리고 **R1이 등록된 필수 관문을 모두 통과하면
R2~R5를 돌리지 않는다**. 통과하지 못하면 실패 유형을 먼저 가르고, 안전상 중대한
결함이나 설정 오류면 남은 GPU 실행도 멈춘다 (지시서 §3).

쓰는 법:

    env -u PYTHONPATH .venv/bin/python scripts/f4_pilot3_register.py --write
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts import f4_control_chain as cc            # noqa: E402
from scripts import f4_gates3 as g3                   # noqa: E402
from scripts import f4_pilot3_plan as plan3           # noqa: E402
from scripts import f4_reward_terms as rt             # noqa: E402
from src import manifest as mf                        # noqa: E402

OUT = PROJECT_ROOT / "reports" / "f4" / "f4_pilot3_registration.json"

#: `[확실]` 출발 체크포인트. v5 평지 재학습의 마지막 판이다.
START_CHECKPOINT = "runs/f1_v5_seed20250615/rsl_rl/model_4999.pt"
START_SHA256 = "5e470900223ac9779cda4e9403c2ae25d21f50967176f07ade4776d629bf6573"

#: `[확실]` 시드 셋을 가른다. 최종은 **한 번만** 쓰고 지금은 보존한다.
TRAIN_SEED = 20271101
VALIDATION_SEED = 20261119
FINAL_SEED = 20271119

#: `[확실]` 예산 (지시서 §6).
NUM_ENVS = 1024
ITERATIONS = 1000
STANDING_ENVS = 512
DODGE_ENVS = 512

#: `[확실]` 상대 마진. **기준선이 바닥이면 쓰지 않는다** - `f4_gates3`의
#: `resolve_threshold`가 절대 문턱으로 갈아타고, 절대 문턱이 없으면 거부한다.
RELATIVE_MARGIN = 1.10
MARGIN_NOTE = (
    "[확실] 1.10은 D412에서 쓴 값을 이어 쓴다. 기준선이 0인 양에 곱해 문턱을 0으로 "
    "만드는 D412 S4의 잘못을 되풀이하지 않는다 - 상대 관문마다 절대 문턱을 **함께** "
    "등록했고, 기준선이 바닥이면 절대 쪽으로 갈아탄다")

#: `[확실]` 폭주 판정. 정확(Clopper-Pearson) 95 % **상한**으로 본다.
RUNAWAY_FOOT_TRAVEL_M = g3.RUNAWAY_FOOT_TRAVEL_M
RUNAWAY_SHARE_CEILING = g3.ABSOLUTE_RUNAWAY_SHARE
CONFIDENCE = g3.CONFIDENCE
INDEPENDENCE_NOTE = (
    "[확실] 정확 이항 구간은 **환경 간 독립**을 가정한다. 이 설정에서 환경마다 "
    "몸통 질량(×[0.8,1.25] 로그균일, startup)·초기 위치(±0.5 m)·방위(±π)·초기 "
    "속도(±0.5 m/s)를 따로 뽑고 서로 접촉하지 않으므로 **근사적으로 독립**이다. "
    "독립이 아닌 쪽: ① 같은 정책·같은 난수 흐름을 쓴다 ② 같은 솔버 배치에서 함께 "
    "풀린다(`njmax` 공유) ③ 정지 창에서 환경마다 **한 판**만 돌므로 판 간 상관은 "
    "없지만 **시드 간 변동은 이 구간에 들어 있지 않다**. 따라서 이 구간은 "
    "'이 시드 안에서 환경을 더 뽑았을 때의 불확실성'이고 시드 간 일반화가 아니다")

#: `[확실]` 평가 단계. `f4_stand_dodge_eval.py`가 그대로 돌리는 계획이다.
EVAL_STAGES: tuple[dict[str, Any], ...] = (
    {"stage": "settle", "what": "리셋 뒤 3 s 안정", "envs": STANDING_ENVS},
    {"stage": "stand30", "what": "0 명령 30 s 정지 창 - 폭주·발 경로·정지 도달",
     "envs": STANDING_ENVS},
    {"stage": "dodge_left", "what": "좌 2.0 m/s 회피 - 첫 2 cm·0.22 m·0.37 m 도달",
     "envs": DODGE_ENVS},
    {"stage": "dodge_right", "what": "우 2.0 m/s 회피 - 같은 세 거리",
     "envs": DODGE_ENVS},
    {"stage": "reversal", "what": "좌→우 방향 전환과 정지 복귀",
     "envs": DODGE_ENVS},
)
#: `[확실]` 회피 거리 (D404 등록값과 같다 - 바꾸면 과거와 못 견준다).
CLEAR_DISTANCES_M = (0.22, 0.37)

#: `[확실]` 손 관절 평가 - 지시서 §1의 마지막 항목과 §5의 목록.
HAND_MEASUREMENTS: tuple[str, ...] = (
    "raw_action (관절별 평균·표준편차·최소·최대)",
    "pre_clip 목표각과 단단한 한계 초과량 (최대·평균)",
    "post_clip 목표각과 초과량 (자르기를 켜면 구성상 0)",
    "관절별 자르기 발생 비율",
    "연속 자르기 지속시간 (스텝·ms)",
    "실제 관절각과 기본각 이탈 (최대·평균)",
    "실제 적용 토크 (최대·평균·포화 비율·최장 연속 포화)",
    "행동 분산과 표준편차 (환경·시간)",
    "발목·무릎·엉덩이의 목표각·토크 변화",
)

#: `[확실]` R1의 필수 관문. 지시서 §3의 여덟 질문을 지표로 옮긴 것이다.
#: `kind == "physical"`은 어떤 마진도 받지 않는다. `relative`는 상대·절대 중
#: **더 엄한 쪽**이 묶고, 기준선이 바닥이면 절대 쪽으로 갈아탄다.
GATES: tuple[dict[str, Any], ...] = (
    {"id": "G1", "question": "손 목표각이 hard limit 안인가",
     "metric": "hand_post_clip_excess_max_rad", "statistic": "max",
     "kind": "physical", "lower_is_better": True, "absolute": 0.0,
     "required": True, "interval": "none",
     "decide_on": "정확히 0", "why": "자르기가 들었는지 보는 구성 검사다"},
    {"id": "G2", "question": "손 토크 포화가 줄었는가",
     "metric": "hand_saturated_step_share", "statistic": "share",
     "kind": "relative", "lower_is_better": True, "absolute": 0.01,
     "required": True, "interval": "clopper_pearson",
     "decide_on": "비율 ≤ 문턱",
     "why": ("자른 목표는 범위 안이므로 |오차| ≤ 1.84 rad → |τ| ≤ 73.6 N·m < 300이다. "
             "그래서 0.01은 넉넉한 천장이다. R0는 0.98 근처라 **떨어진다** - "
             "선정관문이 아니라 **진전관문**이다")},
    {"id": "G3", "question": "정지 도달률이 악화되지 않았는가",
     "metric": "standstill_reached_fail_rate", "statistic": "share",
     "kind": "relative", "lower_is_better": True, "absolute": 0.02,
     "required": True, "interval": "clopper_pearson",
     "decide_on": "비율 ≤ 문턱", "why": "정지 네 조건에 한 번도 이르지 못한 환경의 몫"},
    {"id": "G4", "question": "폭주 비율이 사전등록 기준을 만족하는가",
     "metric": "runaway_share", "statistic": "share",
     "kind": "relative", "lower_is_better": True,
     "absolute": RUNAWAY_SHARE_CEILING, "required": True,
     "interval": "clopper_pearson",
     "decide_on": "정확 95 % **상한** ≤ 문턱",
     "why": ("D412 S4의 자리를 메운다. R0가 0이면 상대 마진이 0이 되므로 절대 "
             "0.02로 갈아탄다. 512환경이라 폭주 4개까지 보여도 통과할 수 있다")},
    {"id": "G5a", "question": "정지 발 경로 중앙값이 악화되지 않았는가",
     "metric": "foot_travel_median_m", "statistic": "median",
     "kind": "relative", "lower_is_better": True, "absolute": 0.05,
     "required": True, "interval": "none",
     "decide_on": "중앙값 ≤ 문턱", "why": "꼬리가 아니라 **몸통**이 나빠졌는지"},
    {"id": "G5b", "question": "정지 발 경로 p95가 악화되지 않았는가",
     "metric": "foot_travel_p95_m", "statistic": "p95",
     "kind": "relative", "lower_is_better": True, "absolute": 0.10,
     "required": True, "interval": "none",
     "decide_on": "p95 ≤ 문턱", "why": "꼬리의 두께"},
    {"id": "G6a", "question": "첫 2 cm 시간이 허용 범위인가",
     "metric": "first_command_to_2cm_s_median", "statistic": "median",
     "kind": "relative", "lower_is_better": True, "absolute": 0.20,
     "required": True, "interval": "none",
     "decide_on": "중앙값 ≤ 문턱", "why": "반응 속도"},
    {"id": "G6b", "question": "0.22 m 회피 시간이 허용 범위인가",
     "metric": "clear_0p22_s_median", "statistic": "median",
     "kind": "relative", "lower_is_better": True, "absolute": 0.50,
     "required": True, "interval": "none",
     "decide_on": "중앙값 ≤ 문턱", "why": "연구 목표의 주 성능 지표"},
    {"id": "G6c", "question": "0.37 m 회피 시간이 허용 범위인가",
     "metric": "clear_0p37_s_median", "statistic": "median",
     "kind": "relative", "lower_is_better": True, "absolute": 0.70,
     "required": True, "interval": "none",
     "decide_on": "중앙값 ≤ 문턱", "why": "더 먼 거리까지 유지되는지"},
    {"id": "G7a", "question": "방향 전환이 유지되는가",
     "metric": "reversal_clear_0p22_s_median", "statistic": "median",
     "kind": "relative", "lower_is_better": True, "absolute": 1.50,
     "required": True, "interval": "none",
     "decide_on": "중앙값 ≤ 문턱", "why": "좌→우 전환 뒤 0.22 m 도달"},
    {"id": "G7b", "question": "정지 복귀가 유지되는가",
     "metric": "recovery_to_standstill_s_median", "statistic": "median",
     "kind": "relative", "lower_is_better": True, "absolute": 2.00,
     "required": True, "interval": "none",
     "decide_on": "중앙값 ≤ 문턱", "why": "명령을 끊은 뒤 정지로 돌아오는 시간"},
    {"id": "G7c", "question": "복귀 실패가 늘지 않았는가",
     "metric": "recovery_fail_rate", "statistic": "share",
     "kind": "relative", "lower_is_better": True, "absolute": 0.01,
     "required": True, "interval": "clopper_pearson",
     "decide_on": "비율 ≤ 문턱", "why": "D413에서 P2·P3가 깨뜨린 관문이다"},
    {"id": "G8a", "question": "낙상이 늘지 않았는가",
     "metric": "fall_rate", "statistic": "share",
     "kind": "physical", "lower_is_better": True, "absolute": 0.0,
     "required": True, "interval": "clopper_pearson",
     "decide_on": "관측 0",
     "why": ("물리 안전이므로 마진을 받지 않는다. R0가 떨어질 수 있다 - "
             "그러면 **진전관문**으로 적고 선정에 쓰지 않는다")},
    {"id": "G8b", "question": "관절 목표 급변이 늘지 않았는가",
     "metric": "command_step_gap_legs_rad", "statistic": "median",
     "kind": "relative", "lower_is_better": True, "absolute": 1.00,
     "required": True, "interval": "none",
     "decide_on": "중앙값 ≤ 문턱", "why": "명령이 바뀌는 한 스텝의 다리 목표 변화"},
    {"id": "G8c", "question": "발목 포화가 늘지 않았는가",
     "metric": "ankle_saturated_step_share", "statistic": "share",
     "kind": "relative", "lower_is_better": True, "absolute": 0.20,
     "required": True, "interval": "none",
     "decide_on": "비율 ≤ 문턱",
     "why": "A1이 손 목표를 고치면서 발목을 해치지 않는지 (D412 §3의 요구)"},
    {"id": "G9", "question": "동시 공중이 생기지 않았는가",
     "metric": "airborne_both_count", "statistic": "count",
     "kind": "physical", "lower_is_better": True, "absolute": 0.0,
     "required": False, "interval": "none",
     "decide_on": "0",
     "why": ("등록 기준 ③과 같은 뜻. **필수에서 뺀다** - 30 s 창에서 R0도 0이 "
             "아닐 수 있고, 뜻을 바꾸지 않으려면 그대로 보고만 한다")},
)

#: `[확실]` 멈출 조건 (지시서 §3·§6).
STOP_CONDITIONS: tuple[str, ...] = (
    "① R1이 **필수 관문 전부**를 통과하면 R2~R5를 **돌리지 않는다**. R1을 "
    "우선 개선 후보로 보고한다",
    "② R1이 G1(목표각이 한계 안)을 깨면 **배선 결함**이다 - 남은 GPU 실행을 "
    "모두 멈추고 배선부터 고친다",
    "③ R1이 G8a(낙상)를 R0보다 나쁘게 깨면 **안전상 중대한 결함**이다 - "
    "남은 GPU 실행을 멈춘다",
    "④ R0와 R1의 학습이 중단·오류로 끝나면 설정 오류를 먼저 가르고, "
    "고치기 전에는 R2~R5를 돌리지 않는다",
    "⑤ R1이 안전·배선 문제 없이 성능 관문만 못 넘으면 R2~R5를 진행한다",
    "⑥ 여섯 조건 × 1시드로 **일반적 성능 우월성을 확정하지 않는다**. "
    "3시드 본학습은 이 등록에 **들어 있지 않다**",
)

#: `[확실]` 바꾸지 않는 것.
OUT_OF_SCOPE: tuple[str, ...] = (
    "D403 논문과 `paper/numbers.csv`",
    "P0~P5 파일럿의 결과·판정과 그 체크포인트",
    "기존 평가 자료 (`reports/f4_*`·`results/`)",
    "최종 평가 시드 20271119 - 이 단계에서 **쓰지 않는다**",
    "등록된 D247 관문과 D412의 S4 판정",
    "상류 Isaac Lab 자산 (`g1.usd`·`g1_minimal.usd`·`unitree.py`)",
    "3시드 본학습 · 실물 로봇 실행·전송",
)

#: `[확실]` 보상 가중치. R0~R5는 **기존 저울을 그대로 쓰고** A1만 더한다.
#: 실효 저울은 `f4_reward_terms`에서 읽는다 - 손으로 적지 않는다.
A1_WEIGHT = plan3.A1_WEIGHT
STANDING_TERM_WEIGHTS = {
    "stand_still_foot_travel": -0.5, "stand_still_feet_air": -0.25,
    "stand_still_knee_deviation": -0.5, "stand_still_base_height": -2.0,
    "stand_still_head_rate": -0.2, "stand_still_both_feet_contact": 0.1,
    "launch_acceleration": 0.5, "dodge_reach": 1.0,
}


def arm_rows() -> list[dict[str, Any]]:
    """조건별 등록 내용. `f4_pilot3_plan`의 설계를 그대로 옮긴다."""
    joints = cc.load_joints()
    clip_cfg = cc.hand_clip_cfg(joints)
    rows = []
    for arm in plan3.ARMS:
        rows.append({
            "arm": arm["arm"],
            "label": arm["label"],
            "stage": 1 if arm["arm"] in ("R0", "R1") else 2,
            "clip": bool(arm["clip"]),
            "clip_cfg": ({k: list(v) for k, v in clip_cfg.items()}
                         if arm["clip"] else None),
            "a1_weight": arm["a1_weight"],
            "a1_joints": arm["a1_joints"],
            "a1_joint_patterns": (list(cc.HAND_PATTERNS)
                                  if arm["a1_joints"] == "hand" else
                                  [".*"] if arm["a1_joints"] == "all" else None),
            "a1_target_source": arm["a1_target_source"],
            "fingers_exclude": list(arm["fingers_exclude"]),
            "exploratory": arm["arm"] == "R5",
            "asks": arm["asks"],
        })
    return rows


def build() -> dict:
    joints = cc.load_joints()
    clip_cfg = cc.hand_clip_cfg(joints)
    checkpoint = PROJECT_ROOT / START_CHECKPOINT
    got = mf.sha256_file(checkpoint) if checkpoint.is_file() else None
    return {
        "stage": "f4_pilot3_registration",
        "registered": "D416 (R0~R5 단계적 파일럿 - 자료 수집 **전에** 고정했다)",
        "approval": ("지시서 2026-11-19 'D416 R0~R5 단계적 PPO 파일럿 승인'. "
                     "R0·R1을 먼저 돌리고 R1이 충분하면 나머지를 멈춘다. "
                     "3시드 본학습·논문 변경·실물 실행은 승인되지 않았다"),
        "scope": {
            "start_checkpoint": START_CHECKPOINT,
            "start_checkpoint_sha256": START_SHA256,
            "start_checkpoint_sha256_now": got,
            "sha256_matches": got == START_SHA256,
            "train_seed": TRAIN_SEED,
            "validation_seed": VALIDATION_SEED,
            "final_seed": FINAL_SEED,
            "final_seed_rule": ("선정 규칙이 후보를 고른 뒤 **한 번만** 쓴다. "
                                "이 단계에서는 쓰지 않고 보존한다"),
            "num_envs": NUM_ENVS,
            "iterations": ITERATIONS,
            "seeds_disjoint": len({TRAIN_SEED, VALIDATION_SEED, FINAL_SEED}) == 3,
            "asset": "g1_minimal.usd (학습) · g1.usd (평가)",
            "obs_dim": 310, "action_dim": 37,
            "physics_dt_s_train": 0.005,
            "command_plan": "phase 3",
            "command_plan_detail": (
                "rel_standing_envs 0.5 · lin_vel_y ±2.0 · lin_vel_x 0~1 · "
                "ang_vel_z ±1.0 · 재표집 1~3 s · 밀기·외력 없음 - **P0~P5와 같다**"),
            "command_plan_correction": (
                "[확실] 처음 쓴 등록에 'phase 5'라고 적었다. phase 5는 밀기·마찰·"
                "초기 자세 흔들기를 더하고 재표집도 0.3~1.0 s로 달라서 '기존 설정의 "
                "추가 학습 기준선'이 되지 못한다. **자료를 하나도 모으기 전에** "
                "phase 3으로 고쳤고, 그 사실을 숨기지 않고 여기 적는다"),
            "arms": arm_rows(),
            "stage1": ["R0", "R1"],
            "stage2": ["R2", "R3", "R4", "R5"],
        },
        "reward_weights_frozen": {
            "A1": A1_WEIGHT,
            "standing_terms": dict(STANDING_TERM_WEIGHTS),
            "stock_effective": {name: rt.effective_weight(name)
                                for name in sorted(rt.TERMS)},
            "stock_joints": {name: list(rt.term_joints(name) or [])
                             for name in sorted(rt.TERMS)},
            "note": ("[확실] 기존 저울은 **그대로** 쓴다. 실효 저울은 G1 설정의 "
                     "`__post_init__`까지 반영한 값이고 `f4_reward_terms`에서 읽었다 "
                     "- 바탕 설정만 읽어 틀린 D414의 잘못을 되풀이하지 않는다"),
        },
        "clip_cfg": {k: list(v) for k, v in clip_cfg.items()},
        "clip_rules": {
            "joints": "손 14개만",
            "bounds": "관절별 **단단한** 한계 (`joint_pos_limits`)",
            "untouched": cc.untouched_joints([j["name"] for j in joints], clip_cfg),
            "problems": cc.clip_problems(clip_cfg, joints),
            "where": ("`JointPositionActionCfg.clip` → "
                      "`JointAction.process_actions`가 저울·기본각을 더한 뒤 "
                      "`clamp_`한다 (`joint_actions.py:176-177`)"),
            "note": ("[확실] 다리·발목·허리·팔은 `(−inf, +inf)`로 남아 `clamp_`가 "
                     "항등이다 - 목표각 경로가 기존과 **같다**"),
        },
        "evaluation": {
            "stages": [dict(s) for s in EVAL_STAGES],
            "standing_envs": STANDING_ENVS,
            "dodge_envs": DODGE_ENVS,
            "clear_distances_m": list(CLEAR_DISTANCES_M),
            "seed": VALIDATION_SEED,
            "hand_measurements": list(HAND_MEASUREMENTS),
            "action_modes": ["deterministic (관측 잡음 꺼짐 - 등록 평가)",
                            "stochastic (관측 잡음 켜짐 + 표집 - 학습과 같은 동작점)"],
            "action_mode_note": ("[확실] 두 동작점을 **함께** 재서 차이를 보고한다 "
                                 "(지시서 §5). 관문 판정은 **결정론 쪽**으로 한다 - "
                                 "D247·D412가 그렇게 쟀기 때문이다"),
        },
        "judgement": {
            "baseline": "R0",
            "baseline_note": ("R0를 **같은 512환경에서 다시 재서** 기준선으로 쓴다. "
                              "P0의 256환경 수치를 옮기지 않는다"),
            "relative_margin": RELATIVE_MARGIN,
            "margin_note": MARGIN_NOTE,
            "runaway_definition_m": RUNAWAY_FOOT_TRAVEL_M,
            "runaway_share_ceiling": RUNAWAY_SHARE_CEILING,
            "confidence": CONFIDENCE,
            "independence_note": INDEPENDENCE_NOTE,
            "gates": [dict(g) for g in GATES],
            "required_gates": [g["id"] for g in GATES if g["required"]],
            "selection_rule": (
                "① R1이 **필수 관문 전부**를 통과하면 R1을 우선 개선 후보로 보고하고 "
                "R2~R5를 돌리지 않는다. ② 통과하지 못하면 실패 유형을 가른다 - "
                "배선(G1)·안전(G8a)이면 멈추고, 성능만이면 R2~R5를 돌린다. "
                "③ 2단계에서는 필수 관문을 모두 통과한 조건 가운데 "
                "**폭주 비율 상한**이 가장 작은 것을 고르고, 같으면 0.22 m 회피 "
                "중앙값이 짧은 것을 고른다. 아무것도 통과하지 못하면 **선택 없음**이다"),
            "forbidden_claims": (
                "[확실] 자르기 뒤 목표각 초과량이 0인 것은 **구성상 당연한 결과**이므로 "
                "PPO 학습 성능 향상으로 주장하지 않는다 (지시서 §5). 손가락 명령 "
                "정상화는 G1·G2로, 학습 효과는 G3~G8로 **따로** 읽는다"),
        },
        "stop_conditions": list(STOP_CONDITIONS),
        "out_of_scope": list(OUT_OF_SCOPE),
        "budget": {
            "per_arm_envs": NUM_ENVS, "per_arm_iterations": ITERATIONS,
            "seeds": 1, "standing_eval_envs": STANDING_ENVS,
            "expected_total_gpu_hours": 1.3,
            "stage1_expected_gpu_hours": round(2 * 345.0 / 3600.0
                                               + 0.47 * (2 / 6.0) * 1.5, 3),
            "note": "[추정] 파일럿 2차 실측(345 s/조건 · 평가 0.47 h/6조건)에서 환산",
        },
        "note": ("[확실] 이 파일을 쓰는 동안 학습도 평가도 돌리지 않았다. "
                 "학습 스크립트가 이 파일을 읽어 조건을 세우므로 손으로 적은 값과 "
                 "돌아간 값이 갈라질 수 없다"),
    }


def registration_problems(payload: dict) -> list[str]:
    """등록 자체의 흠. 하나라도 걸리면 쓰지 않는다."""
    problems: list[str] = []
    scope = payload["scope"]
    if not scope["sha256_matches"]:
        problems.append(
            f"출발 체크포인트 SHA-256이 다르다: 지금 {scope['start_checkpoint_sha256_now']} "
            f"대 등록 {scope['start_checkpoint_sha256']}")
    if not scope["seeds_disjoint"]:
        problems.append("학습·검증·최종 시드가 겹친다")
    if scope["num_envs"] != NUM_ENVS or scope["iterations"] != ITERATIONS:
        problems.append("예산이 승인과 다르다")
    if payload["clip_rules"]["problems"]:
        problems.append(f"제한 사양에 흠이 있다: {payload['clip_rules']['problems']}")
    if len(payload["clip_cfg"]) != 14:
        problems.append(f"제한이 손 14개가 아니다: {len(payload['clip_cfg'])}개")
    if len(payload["clip_rules"]["untouched"]) != 23:
        problems.append("제한이 손이 아닌 관절을 건드린다")
    # 상대 관문마다 절대 문턱이 있어야 한다 (D412 S4의 잘못)
    for gate in payload["judgement"]["gates"]:
        if gate["kind"] == "relative" and gate.get("absolute") is None:
            problems.append(f"{gate['id']}: 상대 관문인데 절대 문턱이 없다")
        if gate["kind"] not in g3.KIND:
            problems.append(f"{gate['id']}: 관문 갈래를 모른다")
    # 지시서 §3의 여덟 질문이 모두 덮였는지
    for need in ("G1", "G2", "G3", "G4", "G5a", "G5b", "G6a", "G6b", "G6c",
                 "G7a", "G7b", "G7c", "G8a", "G8b", "G8c"):
        if not any(g["id"] == need for g in payload["judgement"]["gates"]):
            problems.append(f"관문 {need}가 없다")
    # 1단계는 R0·R1뿐
    stage1 = [a["arm"] for a in scope["arms"] if a["stage"] == 1]
    if stage1 != ["R0", "R1"]:
        problems.append(f"1단계가 R0·R1이 아니다: {stage1}")
    # 자르기 조건의 A1은 자르기 전 목표를 읽어야 한다
    for arm in scope["arms"]:
        if arm["a1_weight"] is not None:
            if arm["clip"] and arm["a1_target_source"] != "pre_clip":
                problems.append(f"{arm['arm']}: 자르기 조건의 A1이 pre_clip이 아니다")
            if abs(arm["a1_weight"]) > abs(A1_WEIGHT) + 1e-12:
                problems.append(f"{arm['arm']}: A1 저울이 등록값을 넘는다")
    if plan3.plan_problems():
        problems.append(f"설계안 자체에 흠이 있다: {plan3.plan_problems()}")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args(argv)
    payload = build()
    problems = registration_problems(payload)

    print(f"출발 체크포인트 {payload['scope']['start_checkpoint']}")
    print(f"  SHA-256 일치: {payload['scope']['sha256_matches']}")
    print(f"시드 학습 {TRAIN_SEED} · 검증 {VALIDATION_SEED} · 최종 {FINAL_SEED}"
          f" (최종은 이 단계에서 **쓰지 않는다**)")
    print(f"예산 {NUM_ENVS}환경 × {ITERATIONS}반복 × 1시드 · 정지 평가 "
          f"{STANDING_ENVS}환경")
    print(f"\n1단계 {payload['scope']['stage1']} · 2단계 "
          f"{payload['scope']['stage2']} (R1이 충분하면 돌리지 않는다)")
    print(f"\n{'조건':>4} {'단계':>4} {'자르기':>7} {'A1':>7} {'A1 관절':>7} "
          f"{'목표 출처':>10} {'손가락 제외':>10}")
    for arm in payload["scope"]["arms"]:
        print(f"{arm['arm']:>4} {arm['stage']:>4} {str(arm['clip']):>7} "
              f"{str(arm['a1_weight']):>7} {str(arm['a1_joints']):>7} "
              f"{str(arm['a1_target_source']):>10} "
              f"{len(arm['fingers_exclude']):>9}개")
    print(f"\n관문 {len(payload['judgement']['gates'])}개 "
          f"(필수 {len(payload['judgement']['required_gates'])}개)")
    for gate in payload["judgement"]["gates"]:
        mark = "필수" if gate["required"] else "참고"
        print(f"  {gate['id']:5} [{gate['kind']:8}] {mark} {gate['metric']:38} "
              f"절대 {gate['absolute']}")
    print(f"\n제한: 손 {len(payload['clip_cfg'])}개 · 건드리지 않는 관절 "
          f"{len(payload['clip_rules']['untouched'])}개 · 흠 "
          f"{payload['clip_rules']['problems'] or '없음'}")
    if problems:
        print("\n등록에 흠이 있다 - 쓰지 않는다:")
        for line in problems:
            print(f"  - {line}")
        return 1
    if args.write:
        if OUT.is_file():
            print(f"\n이미 등록되어 있다 - **덮지 않는다**: {OUT}")
            return 1
        OUT.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                       encoding="utf-8")
        print(f"\n[f4] -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

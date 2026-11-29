"""파일럿 2차(P0~P5)의 조건을 **새 데이터 수집 전에** 못박는다 (D412).

지시서 2026-11-19 §1·§4·§6: 마진 1.10 · T3는 **절대** 기준 · 시드 분리 ·
물리 안전 한계는 마진으로 완화하지 않는다. 모든 값은 **결과를 보기 전에** 정한다.

    env -u PYTHONPATH .venv/bin/python scripts/f4_pilot2_register.py --write
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts import f1_logic as f1            # noqa: E402
from scripts import f4_gates2 as g2           # noqa: E402
from scripts import f4_logic as f4            # noqa: E402
from scripts import f4_reward_plan2 as plan   # noqa: E402
from src import manifest as mf                # noqa: E402

OUT = PROJECT_ROOT / "reports" / "f4" / "f4_pilot2_registration.json"

#: `[확실]` 지시서 §1이 정한 상대 마진. **탐색 단계의 기준**이고 과거 실험에
#: 소급 적용하지 않는다 - D408·D409의 판정은 그대로 둔다.
RELATIVE_MARGIN = 1.10
MARGIN_NOTE = ("[확실] 1.10은 사용자가 2026-11-19에 **지금** 고른 탐색 단계의 "
               "기준이다. 과거 실험에 소급하여 사전등록된 기준으로 취급하지 "
               "않는다. D408·D409의 판정과 D235~D247의 수용 기준은 바뀌지 않는다")

#: `[확실]` 물리 안전 한계 - **마진으로 완화하지 않는다** (지시서 §4).
ABSOLUTE_GATES = ("S1", "S2", "S3", "D1", "D3", "J1b", "J2", "F1", "F2", "T3a", "T3b")
#: `[확실]` 상대 마진을 적용하는 퇴화 관문.
RELATIVE_GATES = ("S4", "D2", "T1", "T2", "J1")

#: `[확실]` T3의 **절대** 기준 (지시서 §4). 기준선 포화율이 0이면 비가 무한대가
#: 되므로 비율로 쓸 수 없다. 두 값 모두 **신규 결과를 보기 전에** 정했다.
#: 근거: ① v5의 손가락 포화는 0.0000 · 0 ms다. ② 균형에 **정당하게** 쓰이는
#: 발목 포화가 비율 0.135 · 최장 159 ms까지 간다. 그래서 "포화가 없다"보다는
#: 넉넉하고 관측된 병증(0.98 · 11,680 ms)보다는 훨씬 낮은 자리에 둔다.
T3_ABSOLUTE_SHARE = 0.05
T3_ABSOLUTE_RUN_MS = 500.0

#: `[확실]` A1이 겨누는 **주 지표**의 절대 기준. 결과를 보기 전에 정한다.
#: 근거: 한계 안이면 0이므로 0.1 rad은 "사실상 한계 안"을 뜻한다. v5 4.7855 ·
#: 새 정책 10.8408 rad에서 와야 하는 거리다. **이 기준을 넘지 못하는 것이 파일럿의
#: 실패를 뜻하지는 않는다** - 측정해야 할 주 지표이고, 판정은 §7의 여섯을 함께 본다.
HAND_TARGET_EXCESS_MAX_RAD = 0.1

#: `[확실]` 시드 분리 (지시서 §6). 학습 시드와 **평가 시드가 겹치는 문제를 없앤다** -
#: 기존 등록 계측기는 기본 시드 20271101을 썼고 그것이 학습 시드였다(D411 ㅁ).
TRAIN_SEED = 20271101          # 여섯 조건 **모두** 같다 (§5)
VALIDATION_SEED = 20261119     # 후보 고정에만 쓴다
FINAL_SEED = 20271119          # **한 번만** 쓴다
#: `[확실]` 등록 계측기(`f1_controller_eval`·`p1_env_check`)도 이 시드로 돌린다.
INSTRUMENT_SEED = FINAL_SEED

PILOT_NUM_ENVS = 1024
PILOT_ITERATIONS = 1000
PILOT_SEEDS = 1
START_CHECKPOINT = "runs/f1_v5_seed20250615/rsl_rl/model_4999.pt"
EXPECTED_OBS_DIM = 310
EXPECTED_ACTION_DIM = 37
ACTION_SCALE = 0.5

#: `[확실]` 본학습 정지 조건 (지시서 §7). 전부 확인하고 **자동으로 시작하지 않는다**.
STOP_CONDITIONS = (
    "A1의 한계 초과 벌점이 실제로 켜졌는가 (학습 로그의 항별 값이 0이 아닌가)",
    "손 관절의 비정상 목표각이 줄었는가 (주 지표: 초과량 최대 rad)",
    "정지 능력을 지켰는가 (발 이동 평균·중앙값·p95 + 폭주 비율)",
    "회피 성능이 퇴화하지 않았는가 (0.22 m·0.37 m·첫 2 cm)",
    "동적 관절·액추에이터 안전 기준을 만족했는가 (D1·J1·J1b·T1·T2·T3)",
    "방향 전환과 복귀가 유지 또는 개선됐는가 (반전 시간·복귀 시간·실패율)",
)

OUT_OF_SCOPE = (
    "4,096환경 × 5,000반복 본학습 - 승인되지 않았다",
    "실물 Unitree G1으로의 정책 전송·실행 - 금지",
    "D403 논문과 기존 체크포인트 변경 - 금지",
    "GF 연속 신호를 관측에 넣는 학습 - 별도 승인 대상",
    "검증되지 않은 실물 허용 토크로 Sim-to-Real 안전성을 주장하는 것 - 하지 않는다",
)


def build() -> dict:
    checkpoint = PROJECT_ROOT / START_CHECKPOINT
    if not checkpoint.is_file():
        raise SystemExit(f"출발 체크포인트가 없다: {checkpoint}")
    start_hash = mf.sha256_file(checkpoint)

    seeds = {TRAIN_SEED, VALIDATION_SEED, FINAL_SEED}
    if len(seeds) != 3:
        raise SystemExit("학습·검증·평가 시드가 겹친다")
    if VALIDATION_SEED in f1.V2_SEEDS or FINAL_SEED in f1.V2_SEEDS:
        raise SystemExit("검증·평가 시드가 등록 학습 시드 셋에 들어 있다")
    if INSTRUMENT_SEED == TRAIN_SEED:
        raise SystemExit("등록 계측기 시드가 학습 시드와 같다 - §6이 없애라는 그 문제다")

    arms = []
    for arm in plan.PILOT_ARMS:
        problems = plan.arm_problems(arm)
        if problems:
            raise SystemExit(f"{arm['arm']}: {problems}")
        arms.append({
            "arm": arm["arm"], "terms": list(arm["terms"]), "why": arm["why"],
            "reward_changes": [
                {"id": p["id"], "name": p["name"], "weight": p["weight"],
                 "gate": p["gate"], "replaces": p.get("replaces"),
                 "measures": p["measures"]}
                for p in plan.arm_plan(arm)],
        })

    gates = []
    for gate in g2.PROPOSED_GATES:
        identifier = gate["id"]
        gates.append({
            "id": identifier, "phase": gate["phase"], "quantity": gate["quantity"],
            "basis": gate["basis"], "why": gate["why"],
            "margin": (RELATIVE_MARGIN if identifier in RELATIVE_GATES
                       else gate.get("margin")),
            "absolute": identifier in ABSOLUTE_GATES,
        })
    gates.append({
        "id": "T3a", "phase": "any", "quantity": "finger_saturated_share",
        "basis": "절대", "threshold": T3_ABSOLUTE_SHARE, "absolute": True,
        "why": "기준선이 0이라 비가 무한대가 되므로 **절대** 기준을 쓴다 (지시서 §4)"})
    gates.append({
        "id": "T3b", "phase": "any", "quantity": "finger_longest_saturated_run_ms",
        "basis": "절대", "threshold": T3_ABSOLUTE_RUN_MS, "absolute": True,
        "why": "포화 **지속시간**의 절대 기준. 손 관절은 11,680 ms 연속이었다"})
    gates.append({
        "id": "A1m", "phase": "any", "quantity": "hand_target_excess_max_rad",
        "basis": "절대", "threshold": HAND_TARGET_EXCESS_MAX_RAD, "absolute": True,
        "why": "A1이 겨누는 **주 지표**. 넘지 못해도 파일럿 실패를 뜻하지는 않고, "
               "§7의 여섯을 함께 본다"})

    return {
        "stage": "f4_pilot2_registration",
        "registered": "D412",
        "frozen_at": "새 데이터 수집 **전**",
        "directive": "사용자 지시서 2026-11-19 'F4 후속 연구 지시'",
        "base_commit": "b16a1fe",
        "margin": {"relative": RELATIVE_MARGIN, "note": MARGIN_NOTE,
                   "absolute_gates": list(ABSOLUTE_GATES),
                   "relative_gates": list(RELATIVE_GATES),
                   "physical_limits_not_relaxed": True},
        "t3_absolute": {"share_max": T3_ABSOLUTE_SHARE,
                        "longest_run_ms_max": T3_ABSOLUTE_RUN_MS,
                        "why": "기준선 포화율 0 → 비가 무한대. 절대 기준으로 가른다"},
        "primary_endpoint": {"quantity": "hand_target_excess_max_rad",
                             "threshold": HAND_TARGET_EXCESS_MAX_RAD,
                             "baseline_v5": 4.7855, "f4_main": 10.8408,
                             "note": "값은 D411 실측이다"},
        "scope": {
            "arms": arms, "num_envs": PILOT_NUM_ENVS,
            "iterations": PILOT_ITERATIONS, "seeds_per_arm": PILOT_SEEDS,
            "train_seed": TRAIN_SEED,
            "start_checkpoint": str(checkpoint),
            "start_checkpoint_sha256": start_hash,
            "obs_dim": EXPECTED_OBS_DIM, "action_dim": EXPECTED_ACTION_DIM,
            "action_scale": ACTION_SCALE,
            "note": ("[확실] 여섯 조건이 **같은** 출발 체크포인트·환경 설정·학습 "
                     "예산을 쓴다. P0는 기존 수치를 복사하는 것이 아니라 같은 "
                     "예산의 추가 학습 효과를 통제하는 조건이다 (§5)"),
        },
        "evaluation": {
            "validation_seed": VALIDATION_SEED, "final_seed": FINAL_SEED,
            "instrument_seed": INSTRUMENT_SEED,
            "rule": ("검증 시드로 후보를 고정한 뒤 최종 평가 시드는 **한 번만** "
                     "쓴다. 등록 계측기도 평가 시드로 돌려 학습 시드와의 겹침을 "
                     "없앤다 (§6)"),
            "compare": ["hand_target_excess_max_rad", "joint_saturated_share",
                        "joint_longest_saturated_run_ms", "foot_travel_mean",
                        "foot_travel_median", "foot_travel_p95", "runaway_share",
                        "both_feet_contact", "standstill_reached_rate",
                        "clear_0p22_s", "clear_0p37_s", "first_move_2cm_s",
                        "reversal_clear_0p22_s", "recovery_to_standstill_s",
                        "recovery_fail_rate", "fall_rate"],
        },
        "gates": gates,
        "judgement_rules": (
            "목표 초과량 감소만으로 성공으로 판정하지 않는다",
            "회피 시간 개선이 토크 포화나 관절 부담 증가로 얻어졌다면 안전성과 "
            "성능을 **갈라** 적는다",
            "6조건 × 1시드로 일반적 성능 우월성을 확정하지 않는다",
            "A1 저울 −0.5가 적절하다는 것은 검증되지 않았다 - 성공이 보장된 값처럼 "
            "다루지 않는다",
            "마진에 따라 달라지는 판정은 **두 값 모두** 적는다",
        ),
        "stop_conditions": list(STOP_CONDITIONS),
        "out_of_scope": list(OUT_OF_SCOPE),
        "cost_estimate": {
            "training_h": plan.pilot_cost_hours(len(arms), PILOT_ITERATIONS),
            "evaluation_h": 0.5,
            "note": "D407 실측 1024환경 × 300반복 = 103.6 s에서 계산했다",
        },
        "reward_weights_frozen": {p["id"]: p["weight"] for p in plan.PROPOSALS},
        "reporting_rule": (
            "학습 도중 보상 가중치를 바꾸지 않는다. 바꾸려면 이 실험을 끝내고 "
            "새 실험 ID로 제안한다. 발 이동은 평균·중앙값·p95를 따로 적고 폭주 "
            "비율을 함께 적는다. 차는 시드 간 흩어짐과 견주어 적는다"),
    }


def main(argv=None) -> int:
    import argparse
    parser = argparse.ArgumentParser(description="파일럿 2차 조건 등록 (D412)")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args(argv)
    payload = build()
    print(json.dumps(payload, indent=1, ensure_ascii=False))
    if args.write:
        if OUT.is_file():
            raise SystemExit(f"이미 등록돼 있다 - 덮지 않는다: {OUT}")
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                       encoding="utf-8")
        print(f"[f4] -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

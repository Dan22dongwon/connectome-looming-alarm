"""본학습 **시작 전** 조건을 고정하고 등록한다 (D408, 지시서 2026-11-18 §1·§5).

무엇을 못 박는가 `[확실]`: 출발 체크포인트의 sha256 · 관측·행동 차원 · 보상 항과 저울 ·
phase3 명령 분포 · 학습 시드 셋 · **검증 시드와 최종 평가 시드(서로 다르고 학습 시드와도
다르다)** · 체크포인트 **선택 규칙** · 등록된 수용 기준의 출처 · 안전성 점검 지표.

이 파일이 만든 `reports/f4/f4_main_registration.json`은 `scripts/f4_train.py`가 학습에
들어가기 **전에** 읽어 관측·행동 차원과 출발 해시를 대조한다 - 다르면 멈춘다.

    env -u PYTHONPATH .venv/bin/python scripts/f4_main_register.py --write
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts import f1_logic as f1            # noqa: E402
from scripts import f4_logic as f4            # noqa: E402
from scripts import f4_train as tr            # noqa: E402

OUT = PROJECT_ROOT / "reports" / "f4" / "f4_main_registration.json"

#: `[확실]` 이번 본학습의 규모 (사용자 승인 2026-11-18).
MAIN_NUM_ENVS = 4096
MAIN_ITERATIONS = 5000
MAIN_PHASE = 3
#: `[확실]` 학습 시드 셋. D236 ①에 등록된 세 시드를 그대로 쓴다 - v5와 같은 셋이라
#: 시드 효과를 견줄 수 있다.
MAIN_SEEDS: tuple[int, ...] = f1.V2_SEEDS
#: `[확실]` 관측·행동 차원. v5 학습 기록의 값이다
#: (`runs/f1_v5_seed20250615/train.log:144-156`). 다르면 학습에 들어가지 않는다.
EXPECTED_OBS_DIM = 310
EXPECTED_ACTION_DIM = 37

#: `[확실]` **검증 시드**(체크포인트 선택용)와 **최종 평가 시드**. 둘은 서로 다르고
#: **학습 시드 셋에 없다** - 지시서 §5의 분리 요구다.
VALIDATION_SEED = 20261118
FINAL_SEED = 20271231

#: `[확실]` 후보 체크포인트를 고르는 자리 (새로 돈 반복의 비율).
CANDIDATE_FRACTIONS: tuple[float, ...] = (0.6, 0.8, 1.0)

#: `[확실]` 통과 관문 (검증 시드에서 본다). 하나라도 깨지면 **그 후보는 버린다** -
#: 관문을 낮추지 않는다.
SELECTION_GATES: tuple[tuple[str, str], ...] = (
    ("정지 판정 통과율", "정지/standstill_reached_s의 실패율이 0.0 (256/256 도달)"),
    ("넘어짐", "균형/fall_rate와 균형/reversal_fall_rate의 평균이 모두 0.0"),
    ("복귀 실패", "복귀/recovery_to_standstill_s의 실패율 ≤ 0.01"),
    ("자세 한계", "안전/posture_problems가 비어 있다 (무릎 ≤ 0.6 rad · 높이 ≥ 0.70 m · "
                 "기울기 ≤ 45°, D247 등록 값)"),
    ("연한 관절 한계", "안전/soft_limit_violation_share의 최댓값이 0.0"),
)

#: `[확실]` 관문을 넘은 후보 가운데 **이 점수의 최솟값**을 고른다. 네 비율의 합이고
#: 모두 **낮을수록 좋은** 양이며, 분모는 **같은 검증 시드에서 잰 v5**다. 동점이면 더
#: 이른 반복을 고른다(과적합을 덜 믿는다).
SELECTION_SCORE: tuple[tuple[str, str], ...] = (
    ("회피", "clear_0p22_s", "median"),
    ("균형", "reversal_clear_0p22_s", "median"),
    ("정지", "foot_travel_m", "p95"),
    ("복귀", "recovery_to_standstill_s", "median"),
)


def build() -> dict:
    from src import manifest as mf

    config = mf.load_config(PROJECT_ROOT / "configs" / "F3_connectome.yaml")
    detail = (config.get("extensions") or {}).get("control_detail") or {}
    start = Path((detail.get("low_level_checkpoints") or {})["v5"])
    if not start.is_file():
        raise SystemExit(f"출발 체크포인트가 없다: {start}")
    digest = mf.sha256_file(start)
    registered = (detail.get("controller_hashes") or {}).get("v5", "")
    if digest != registered.removeprefix("sha256:"):
        raise SystemExit(f"출발 체크포인트 해시가 설정과 다르다: {digest} 대 {registered}")

    return {
        "stage": "f4_main_registration",
        "registered": "D408 (본학습 승인·조건 고정·선택 규칙)",
        "approved": ("사용자 지시서 2026-11-18 'F4 Phase 3 PPO 본학습 승인' · "
                     "기준 커밋 177aa89"),
        "scope": {
            "phase": MAIN_PHASE,
            "num_envs": MAIN_NUM_ENVS,
            "iterations_per_seed": MAIN_ITERATIONS,
            "seeds": list(MAIN_SEEDS),
            "start_policy": "v5",
            "start_checkpoint": str(start),
            "start_checkpoint_sha256": digest,
            "run_id_pattern": "f4_main_phase3_seed<시드>",
            "note": ("[확실] 파일럿(`f4_phase*_seed*`)과 **다른 실행 ID**다 - 기존 학습 "
                     "로그와 충돌하지 않는다"),
        },
        "interfaces": {
            "obs_dim": EXPECTED_OBS_DIM,
            "action_dim": EXPECTED_ACTION_DIM,
            "action_scale": f4.ACTION_SCALE,
            "action_note": "관절 목표[rad] = 기본 자세 + 0.5 × 행동",
            "source": "runs/f1_v5_seed20250615/train.log:144-156",
        },
        "reward_plan": [dict(term) for term in f4.REWARD_PLAN],
        "reward_plan_problems": f4.reward_plan_problems(),
        "reward_change_rule": ("[확실] 학습 도중 저울을 바꾸지 않는다. 바꾸려면 이 실험을 "
                               "끝내고 **새 실험 ID로 따로 제안한다** (지시서 §3)"),
        "command_plan": {k: (list(v) if isinstance(v, tuple) else v)
                         for k, v in tr.PHASE_COMMANDS[MAIN_PHASE].items()},
        "extra_reward_terms": list(tr.PHASE_EXTRA_TERMS[MAIN_PHASE]),
        "standing_reward_terms": list(tr.STANDING_TERMS),
        "evaluation": {
            "validation_seed": VALIDATION_SEED,
            "final_seed": FINAL_SEED,
            "seeds_are_disjoint_from_training": (
                VALIDATION_SEED not in MAIN_SEEDS and FINAL_SEED not in MAIN_SEEDS
                and VALIDATION_SEED != FINAL_SEED),
            "num_envs": 256,
            "stages": ["settle", "stand30", "dodge", "reversal"],
            "baseline": ("같은 시드에서 **v5를 다시 잰다** - 초기 상태와 명령 계획이 "
                         "같아야 견줄 수 있다"),
            "metric_groups": [name for name, _ in f4.METRIC_GROUPS],
        },
        "selection": {
            "candidate_fractions": list(CANDIDATE_FRACTIONS),
            "gates": [{"name": n, "rule": r} for n, r in SELECTION_GATES],
            "score": [{"group": g, "metric": m, "statistic": s}
                      for g, m, s in SELECTION_SCORE],
            "score_rule": ("[확실] 관문을 넘은 후보 가운데 네 비율(후보/같은 검증 시드의 "
                           "v5)의 **합이 가장 작은** 것. 동점이면 더 이른 반복. 관문을 "
                           "넘은 후보가 없으면 **그 시드는 선택 없음**으로 적고 관문을 "
                           "낮추지 않는다"),
            "data_separation": ("[확실] 선택은 검증 시드, 최종 보고는 평가 시드다 - "
                                "같은 자료로 고르고 자랑하지 않는다 (지시서 §5)"),
        },
        "acceptance_criteria": {
            "source": "f1_logic.v2_verdict (D235 기준 ①~④ · D247 ⑥) - **바꾸지 않는다**",
            "stand_foot_travel_m": f1.V2_STAND_FOOT_TRAVEL_M,
            "dodge_fall_rate": f1.V2_DODGE_FALL_RATE,
            "posture_limits": dict(f4.POSTURE_LIMITS),
            "standstill": dict(f4.STANDSTILL),
        },
        "safety_checks": list(dict(f4.METRIC_GROUPS)["안전"]),
        "safety_rule": ("[확실] 기존 v5보다 위험한 동작이 늘면 **정지 성능이 좋아져도 "
                        "최종 성공으로 적지 않는다** (지시서 §6)"),
        "out_of_scope": [
            "실 로봇 전송·실행 (승인하지 않았다)",
            "GF 발화를 관측에 넣는 학습 (별도 승인 대상, 지시서 §7)",
            "D403 논문의 자동 수정 (하지 않는다, 지시서 §8)",
            "보상 저울 변경 (새 실험 ID로 따로 제안한다)",
        ],
        "cost_estimate": f4.gpu_hours_estimate(MAIN_NUM_ENVS, MAIN_ITERATIONS),
        "reporting_rule": ("[확실] 발 이동은 **평균·중앙값·p95를 따로** 적는다. 회피시간 "
                           "0.00182 s 차이를 유의한 개선으로 단정하지 않는다. 가장 좋은 "
                           "시드 하나로 전체 성공을 주장하지 않는다 (지시서 §4·§5)"),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="본학습 조건 등록 (D408)")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args(argv)
    payload = build()
    problems = payload["reward_plan_problems"]
    if problems:
        raise SystemExit("보상 계획이 규칙을 지키지 않는다: " + "; ".join(problems))
    if not payload["evaluation"]["seeds_are_disjoint_from_training"]:
        raise SystemExit("검증·평가 시드가 학습 시드와 겹친다 (지시서 §5)")
    text = json.dumps(payload, indent=1, ensure_ascii=False) + "\n"
    if args.write:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(text, encoding="utf-8")
        print(f"[f4] 등록 -> {OUT}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

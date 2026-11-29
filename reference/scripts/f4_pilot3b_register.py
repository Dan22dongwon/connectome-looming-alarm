r"""셀 ②·③ 평가의 **사전등록** (D419 §3). 자료를 모으기 **전에** 돌리고 커밋한다.

무엇을 가리는 실험인가 `[확실]`: D417의 구간 평가는 자르기를 켤 길이 아예 없었다
(D418 ㄷ). 그래서 보고된 정지·회피·복귀 비교는 **셀 ④**(R1 가중치 + 자르기 없음)와
셀 ①을 견준 것이고, 비어 있던 두 칸을 이제 채운다:

| 셀 | 가중치 | 자르기 | 상태 | 무엇을 재는가 |
|---|---|---|---|---|
| ① | R0 | OFF | 있음 (D417) | 기준선 |
| **②** | **R0** | **ON** | **이번에 잰다** | **A: 자르기 자체**(물리) |
| **③** | **R1** | **ON** | **이번에 잰다** | **B를 가르는 짝 - R1을 배운 그대로** |
| ④ | R1 | OFF | 있음 (D417) | D417이 실제로 본 칸 |

A = ② − ①(가중치 고정) · B = ③ − ②(자르기 고정).

**새 학습은 없다** - 기존 체크포인트를 평가만 한다. 승인되지 않은 것: PPO 재학습 ·
R2~R5 · 3시드 본학습.

쓰는 법:

    env -u PYTHONPATH .venv/bin/python scripts/f4_pilot3b_register.py --write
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
from scripts import f4_joint_limits as jl             # noqa: E402
from src import manifest as mf                        # noqa: E402

OUT = PROJECT_ROOT / "reports" / "f4" / "f4_pilot3b_registration.json"

#: `[확실]` 평가할 체크포인트. D417이 쓴 것과 **같은 파일**이다.
CHECKPOINTS: dict[str, str] = {
    "R0": "runs/f4_pilot3_R0_seed20271101/rsl_rl/model_5998.pt",
    "R1": "runs/f4_pilot3_R1_seed20271101/rsl_rl/model_5998.pt",
}
#: `[확실]` D417이 적어 둔 해시. 같은 파일을 쓰는지 대조한다.
CHECKPOINT_SHA256: dict[str, str] = {
    "R0": "f7d9a189304af84465f1d500d32eba0cffe17ec98c8e0e11ef22813fd6adc9b9",
    "R1": "d10683ddf03c64a056ee3fd252202a47aacd018d5b91f5b30f9230303e2fcd21",
}
#: `[확실]` 학습 기록 - 자르기 설정을 맞대는 데 쓴다.
TRAIN_JSON: dict[str, str] = {
    "R0": "runs/f4_pilot3_R0_seed20271101/train.json",
    "R1": "runs/f4_pilot3_R1_seed20271101/train.json",
}
#: `[확실]` 평가 시드와 규모. **최종 평가 시드 20271119는 쓰지 않는다.**
VALIDATION_SEED = 20261119
FINAL_SEED_FORBIDDEN = 20271119
SEGMENT_ENVS = 512
CHAIN_ENVS = 128
MAX_VY_M_S = 2.0
STAGES = ("settle", "stand30", "dodge", "reversal")
CLEAR_DISTANCES_M = (0.22, 0.37)

#: `[확실]` 결과 파일 경로를 **미리 못박는다** (지시서 §3).
RESULT_PATHS: dict[str, str] = {
    "cell2_segment": "reports/f4_stand_dodge_R0clip_val20261119.json",
    "cell2_chain": "reports/f4_clip_audit_R0clip_s20261119.json",
    "cell3_segment": "reports/f4_stand_dodge_R1clip_val20261119.json",
    "comparison": "reports/f4/f4_pilot3b_comparison.json",
}
#: `[확실]` 이미 있는 두 칸의 출처. 새로 재지 않는다.
EXISTING_PATHS: dict[str, str] = {
    "cell1_segment": "reports/f4_stand_dodge_R0_val20261119.json",
    "cell1_chain": "reports/f4_clip_audit_R0_s20261119.json",
    "cell4_segment": "reports/f4_stand_dodge_R1_val20261119.json",
    "cell4_chain": "reports/f4_clip_audit_R1_s20261119.json",
}

#: `[확실]` 네 조건을 같은 자로 견줄 지표 (지시서 §4).
METRICS: tuple[dict[str, str], ...] = (
    {"id": "M1", "metric": "foot_travel_median_m", "what": "정지 발 이동 중앙값"},
    {"id": "M2", "metric": "foot_travel_p95_m", "what": "정지 발 이동 p95"},
    {"id": "M3", "metric": "runaway_share", "what": "폭주 환경 비율 (정확 95 % 구간)"},
    {"id": "M4", "metric": "airborne_share_of_samples",
     "what": "양발 동시 공중 비율 (분모를 함께 적는다)"},
    {"id": "M5", "metric": "head_rate_rms_median", "what": "머리 흔들림"},
    {"id": "M6", "metric": "base_speed_median", "what": "몸통 흔들림"},
    {"id": "M7", "metric": "clear_0p22_s_median", "what": "0.22 m 회피시간"},
    {"id": "M8", "metric": "clear_0p37_s_median", "what": "0.37 m 회피시간"},
    {"id": "M9", "metric": "first_command_to_2cm_s_median", "what": "첫 2 cm"},
    {"id": "M10", "metric": "reversal_clear_0p22_s_median", "what": "방향 반전시간"},
    {"id": "M11", "metric": "recovery_to_standstill_s_median", "what": "정지 복귀시간"},
    {"id": "M12", "metric": "fall_rate", "what": "넘어짐률"},
    {"id": "M13", "metric": "recovery_fail_rate", "what": "복귀 실패율"},
    {"id": "M14", "metric": "hand_torque_abs_max_nm", "what": "손 관절 실제 토크 최대"},
    {"id": "M15", "metric": "hand_saturated_step_share", "what": "손 관절 포화율"},
    {"id": "M16", "metric": "hand_clip_step_share", "what": "손 자르기 빈도"},
    {"id": "M17", "metric": "hand_clip_longest_run_ms", "what": "손 자르기 연속 지속시간"},
    {"id": "M18", "metric": "hand_raw_action_abs_max", "what": "원시 행동 최대"},
    {"id": "M19", "metric": "hand_post_clip_excess_max_rad",
     "what": "실제 PD 목표각의 한계 초과량 (자르기 뒤)"},
    {"id": "M20", "metric": "hand_pre_clip_excess_max_rad",
     "what": "자르기 **전** 목표각 초과량"},
)

#: `[확실]` 실행 전 검증 (지시서 §2). 하나라도 걸리면 돌리지 않는다.
PRERUN_CHECKS: tuple[str, ...] = (
    "① 자르기 경계는 D418의 **USD 기반 고친 값**이다 (`f4_joint_limits.json`)",
    "② 손 관절 **14개만** 자른다 · 비대상 **23개**는 `(−inf, +inf)`로 남는다",
    "③ 관측 310차원 · 행동 37차원을 그대로 둔다",
    "④ 체크포인트 SHA-256이 D417의 기록과 같다",
    "⑤ R0·R1을 **같은 평가 환경·같은 시드·같은 명령 계획**으로 돌린다",
    "⑥ `cfg.clip`의 실제 적용 여부를 실행 기록에 남긴다 "
    "(`action_term_clip_present`·`action_term_clip_finite_joints`)",
    "⑦ 학습 환경과 평가 환경의 자르기 설정을 **자동으로 맞댄다** "
    "(`train_eval_clip_check`) - 어긋나면 크기를 적는다",
    "⑧ 자르기가 들었는지 **측정값으로** 확인한다 - 설정이 ON이라는 이유만으로 "
    "판정하지 않는다 (`hand_post_clip_excess_max_rad` · `hand_torque_abs_max_nm` · "
    "`hand_clip_step_share`)",
)

#: `[확실]` 측정으로 자르기를 판정하는 기준. 셋을 **모두** 만족해야 ON으로 본다.
CLIP_EVIDENCE: dict[str, Any] = {
    "post_clip_excess_max_rad": 0.0,
    "post_clip_excess_rule": "자르기 뒤 손 목표 초과량이 **정확히 0**이어야 한다",
    "hand_torque_ceiling_nm": 73.6,
    "hand_torque_rule": ("손 토크 최대가 **40 × 1.84 = 73.6 N·m 이하**여야 한다. "
                         "자르기가 없으면 300 N·m에 닿는다"),
    "clip_step_share_min": 0.5,
    "clip_step_share_rule": ("자르기 발생 비율이 0.5를 넘어야 한다 - 정책이 한계 "
                             "밖을 계속 겨누므로 켜져 있으면 거의 매 걸음 걸린다"),
    "off_rule": ("자르기 OFF 조건에서는 발생 비율이 **정확히 0**이고 손 토크가 "
                 "73.6 N·m를 넘어야 한다 (D417에서 300.00이었다)"),
}

#: `[확실]` 답할 물음 (지시서 §5).
QUESTIONS: tuple[dict[str, str], ...] = (
    {"id": "Q1", "ask": "자르기만 적용해도 정지·회피 성능이 달라지는가",
     "answered_by": "② − ① (가중치 고정)"},
    {"id": "Q2", "ask": "자르기 ON에서 R1이 R0보다 개선되는가",
     "answered_by": "③ − ② (자르기 고정)"},
    {"id": "Q3", "ask": ("D417의 정지 악화는 학습된 정책의 문제였는가, "
                         "평가 조건 불일치의 영향이었는가"),
     "answered_by": "③ 대 ④ (가중치 고정, 자르기만 다르다)"},
    {"id": "Q4", "ask": "손 제어를 정상화하면서 정지·회피를 유지할 수 있는가",
     "answered_by": "② 또는 ③이 ①의 정지·회피 수준을 지키는가"},
)

#: `[확실]` 바꾸지 않는 것.
OUT_OF_SCOPE: tuple[str, ...] = (
    "D417의 수치와 판정 - **소급 변경하지 않는다**",
    "D403 논문과 `paper/numbers.csv`",
    "기존 체크포인트와 원시 실험 결과 (읽기만 한다)",
    "P0~P5 파일럿의 결과·판정",
    "상류 Isaac Lab 자산",
    f"최종 평가 시드 {FINAL_SEED_FORBIDDEN} - 쓰지 않는다",
    "PPO 재학습 · R2~R5 추가 학습 · 3시드 본학습 - 승인되지 않았다",
)

#: `[확실]` 실측에서 환산한 비용 (D418 §3과 같다).
RUNS: tuple[dict[str, Any], ...] = (
    {"run": "셀 ② 구간 평가", "cell": "②", "weights": "R0", "clip": True,
     "script": "scripts/f4_stand_dodge_eval.py", "envs": SEGMENT_ENVS,
     "seconds": 120, "out": RESULT_PATHS["cell2_segment"]},
    {"run": "셀 ② 제어 사슬 감사", "cell": "②", "weights": "R0", "clip": True,
     "script": "scripts/f4_clip_audit.py", "envs": CHAIN_ENVS,
     "seconds": 62, "out": RESULT_PATHS["cell2_chain"]},
    {"run": "셀 ③ 구간 평가", "cell": "③", "weights": "R1", "clip": True,
     "script": "scripts/f4_stand_dodge_eval.py", "envs": SEGMENT_ENVS,
     "seconds": 120, "out": RESULT_PATHS["cell3_segment"]},
)


def build() -> dict:
    limits = jl.load()
    clip_cfg = limits["hand_clip_cfg"]
    joints = cc.load_joints()
    names = [j["name"] for j in joints]
    sha_now = {}
    for label, rel in CHECKPOINTS.items():
        path = PROJECT_ROOT / rel
        sha_now[label] = mf.sha256_file(path) if path.is_file() else None
    total = sum(r["seconds"] for r in RUNS)
    return {
        "stage": "f4_pilot3b_registration",
        "registered": "D419 (셀 ②·③ 평가 - 자료 수집 **전에** 고정했다)",
        "approval": ("지시서 2026-11-19 'D419 손 관절 제한 효과 분리 실험 승인'. "
                     "**평가만** 승인되었다 - PPO 재학습·R2~R5·3시드 본학습은 "
                     "승인되지 않았다"),
        "base_commit": "44451c3",
        "cells": {
            "①": {"weights": "R0", "clip": False, "status": "있음",
                  "source": EXISTING_PATHS["cell1_segment"]},
            "②": {"weights": "R0", "clip": True, "status": "이번에 잰다",
                  "source": RESULT_PATHS["cell2_segment"]},
            "③": {"weights": "R1", "clip": True, "status": "이번에 잰다",
                  "source": RESULT_PATHS["cell3_segment"]},
            "④": {"weights": "R1", "clip": False, "status": "있음",
                  "source": EXISTING_PATHS["cell4_segment"]},
        },
        "contrasts": {
            "A": {"contrast": "② − ①", "holds_fixed": "가중치 (R0)",
                  "isolates": "자르기 자체 (물리)"},
            "B": {"contrast": "③ − ②", "holds_fixed": "자르기 (ON)",
                  "isolates": "재학습된 정책 가중치"},
            "Q3": {"contrast": "③ 대 ④", "holds_fixed": "가중치 (R1)",
                   "isolates": "평가 조건 불일치의 몫"},
        },
        "scope": {
            "checkpoints": dict(CHECKPOINTS),
            "checkpoint_sha256_registered": dict(CHECKPOINT_SHA256),
            "checkpoint_sha256_now": sha_now,
            "sha256_matches": all(sha_now[k] == CHECKPOINT_SHA256[k]
                                  for k in CHECKPOINTS),
            "train_json": dict(TRAIN_JSON),
            "validation_seed": VALIDATION_SEED,
            "final_seed_forbidden": FINAL_SEED_FORBIDDEN,
            "segment_envs": SEGMENT_ENVS,
            "chain_envs": CHAIN_ENVS,
            "chain_modes": ["det", "stoch"],
            "max_vy_m_s": MAX_VY_M_S,
            "stages": list(STAGES),
            "clear_distances_m": list(CLEAR_DISTANCES_M),
            "obs_dim": 310, "action_dim": 37,
            "training_runs": 0,
        },
        "clip": {
            "source": "reports/f4/f4_joint_limits.json (D418 §1 고친 경계)",
            "cfg": {k: list(v) for k, v in clip_cfg.items()},
            "n_joints": len(clip_cfg),
            "untouched_joints": cc.untouched_joints(
                names, {k: tuple(v) for k, v in clip_cfg.items()}),
            "bound_problems": jl.rounded_bound_problems(clip_cfg,
                                                        limits["joints"]),
            "residual_excess_rad": jl.residual_excess(clip_cfg, limits["joints"]),
            "train_eval_mismatch_expected_rad": 2.03e-06,
            "train_eval_mismatch_note": (
                "[확실] R1은 D416의 **둥근** 경계로 배웠고 여기서는 D418의 고친 "
                "경계로 잰다. 손 관절마다 최대 2.03e-06 rad 어긋나고 토크로는 "
                "40 × 2.03e-06 = 8.1e-05 N·m다. 지시서 §2가 'USD 기반 고친 한계를 "
                "쓰라'고 했으므로 고친 쪽을 쓰고, 어긋남을 "
                "`train_eval_clip_check`로 **자동 기록**한다"),
        },
        "prerun_checks": list(PRERUN_CHECKS),
        "clip_evidence_rules": dict(CLIP_EVIDENCE),
        "metrics": [dict(m) for m in METRICS],
        "questions": [dict(q) for q in QUESTIONS],
        "result_paths": dict(RESULT_PATHS),
        "existing_paths": dict(EXISTING_PATHS),
        "runs": [dict(r) for r in RUNS],
        "budget": {
            "total_seconds": total,
            "total_gpu_hours": round(total / 3600.0, 4),
            "training_runs": 0,
            "note": "[추정] D417의 실측(구간 119~120 s · 사슬 61~62 s)에서 환산",
        },
        "judgement": {
            "relative_margin": g3.RELATIVE_MARGIN if hasattr(
                g3, "RELATIVE_MARGIN") else 1.10,
            "runaway_definition_m": g3.RUNAWAY_FOOT_TRAVEL_M,
            "runaway_ceiling": g3.ABSOLUTE_RUNAWAY_SHARE,
            "confidence": g3.CONFIDENCE,
            "baseline": "① (R0 + 자르기 OFF)",
            "note": ("[확실] 이번 실험의 목적은 **성능 판정이 아니라 원인 분리**다. "
                     "그래서 새 선정 관문을 등록하지 않고, D416의 관문 정의를 "
                     "**같은 자**로 네 칸에 적용해 비교만 한다. 1시드이므로 "
                     "일반적 성능 우월성을 단정하지 않는다"),
        },
        "out_of_scope": list(OUT_OF_SCOPE),
        "d417_untouched": ("[확실] D417의 수치와 판정은 **소급 변경하지 않는다**. "
                           "기존 R1 평가에 자르기가 적용되지 않았다는 사실을 "
                           "따로 적고, D419의 수치를 **별도로** 제시한다"),
        "note": ("[확실] 이 파일을 쓰는 동안 아무것도 돌리지 않았다. 평가 "
                 "스크립트가 이 파일의 경계를 읽어 쓰므로 손으로 적은 값과 돌아간 "
                 "값이 갈라질 수 없다"),
    }


def registration_problems(payload: dict) -> list[str]:
    problems: list[str] = []
    scope = payload["scope"]
    if not scope["sha256_matches"]:
        problems.append(f"체크포인트 SHA-256이 다르다: {scope['checkpoint_sha256_now']}")
    if scope["validation_seed"] == scope["final_seed_forbidden"]:
        problems.append("검증 시드가 최종 시드와 같다")
    if scope["training_runs"] != 0:
        problems.append("학습이 들어 있다 - 승인 범위를 넘는다")
    clip = payload["clip"]
    if clip["n_joints"] != 14:
        problems.append(f"자르기가 손 14개가 아니다: {clip['n_joints']}개")
    if len(clip["untouched_joints"]) != 23:
        problems.append(f"건드리지 않는 관절이 23개가 아니다: "
                        f"{len(clip['untouched_joints'])}개")
    if clip["bound_problems"]:
        problems.append(f"경계에 흠이 있다: {clip['bound_problems'][:2]}")
    if max(clip["residual_excess_rad"].values()) != 0.0:
        problems.append("고친 경계인데 잔차가 0이 아니다")
    if scope["obs_dim"] != 310 or scope["action_dim"] != 37:
        problems.append("관측·행동 차원이 바뀌었다")
    # 결과 경로가 꼴을 지키는가. **이미 있는지**는 등록을 쓰는 순간에만 따진다
    # (`output_collisions`) - 평가가 끝난 뒤에는 당연히 있기 때문이다.
    for key, rel in payload["result_paths"].items():
        if not rel.startswith("reports/"):
            problems.append(f"{key}: 결과 경로가 reports/ 밑이 아니다 ({rel})")
    for key, rel in payload["existing_paths"].items():
        if not (PROJECT_ROOT / rel).is_file():
            problems.append(f"{key}: 있어야 할 기존 파일이 없다 ({rel})")
    # 네 칸이 2×2를 채우는가
    cells = payload["cells"]
    seen = {(c["weights"], c["clip"]) for c in cells.values()}
    if seen != {("R0", False), ("R0", True), ("R1", False), ("R1", True)}:
        problems.append(f"2×2가 채워지지 않았다: {sorted(seen)}")
    # 대조마다 한 요인만
    for name, row in payload["contrasts"].items():
        left, right = (s.strip() for s in
                       row["contrast"].replace("대", "−").split("−"))
        if left not in cells or right not in cells:
            problems.append(f"{name}: 없는 셀을 가리킨다 ({row['contrast']})")
            continue
        a, b = cells[left], cells[right]
        differs = [k for k in ("weights", "clip") if a[k] != b[k]]
        if len(differs) != 1:
            problems.append(f"{name}: 달라야 하는 요인이 하나인데 {differs}다")
    if len(payload["metrics"]) < 18:
        problems.append("지시서 §4의 지표가 모자란다")
    if len(payload["questions"]) != 4:
        problems.append("Q1~Q4가 아니다")
    return problems


def output_collisions(payload: dict) -> list[str]:
    """등록을 **쓰는 순간**에만 보는 검사: 결과 파일을 덮어쓰지 않는지."""
    out = []
    for key, rel in payload["result_paths"].items():
        if (PROJECT_ROOT / rel).exists():
            out.append(f"{key}: 이미 있는 파일을 가리킨다 - 덮지 않는다 ({rel})")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args(argv)
    payload = build()
    problems = registration_problems(payload)

    print(f"기준 커밋 {payload['base_commit']} · 검증 시드 "
          f"{payload['scope']['validation_seed']} · 최종 시드 "
          f"{payload['scope']['final_seed_forbidden']}는 **쓰지 않는다**")
    print(f"체크포인트 SHA-256 일치: {payload['scope']['sha256_matches']}")
    print(f"\n{'셀':3} {'가중치':>5} {'자르기':>6} {'상태':>10}  출처/결과")
    for name, cell in payload["cells"].items():
        print(f"{name:3} {cell['weights']:>5} {str(cell['clip']):>6} "
              f"{cell['status']:>10}  {cell['source']}")
    print("\n대조")
    for key, row in payload["contrasts"].items():
        print(f"  {key:3} {row['contrast']:8} 고정 {row['holds_fixed']:12} → "
              f"{row['isolates']}")
    clip = payload["clip"]
    print(f"\n자르기: 손 {clip['n_joints']}개 · 건드리지 않는 관절 "
          f"{len(clip['untouched_joints'])}개 · 잔차 최대 "
          f"{max(clip['residual_excess_rad'].values()):.1e} rad · 흠 "
          f"{clip['bound_problems'] or '없음'}")
    print(f"  학습·평가 어긋남 예상 {clip['train_eval_mismatch_expected_rad']:.2e} rad "
          f"(토크 {40 * clip['train_eval_mismatch_expected_rad']:.1e} N·m)")
    print("\n실행 (학습 0건)")
    for row in payload["runs"]:
        print(f"  셀 {row['cell']} {row['run']:18} {row['envs']:4d}환경 "
              f"{row['seconds']:4d} s → {row['out']}")
    print(f"  합 {payload['budget']['total_seconds']} s = "
          f"**{payload['budget']['total_gpu_hours']} GPU h**")
    if problems:
        print("\n등록에 흠이 있다 - 쓰지 않는다:")
        for line in problems:
            print(f"  - {line}")
        return 1
    if args.write:
        if OUT.is_file():
            print(f"\n이미 등록되어 있다 - **덮지 않는다**: {OUT}")
            return 1
        collisions = output_collisions(payload)
        if collisions:
            print("\n결과 파일이 이미 있다 - 등록하지 않는다:")
            for line in collisions:
                print(f"  - {line}")
            return 1
        OUT.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                       encoding="utf-8")
        print(f"\n[f4] -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

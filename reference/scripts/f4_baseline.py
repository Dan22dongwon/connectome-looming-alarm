r"""후속 운동 제어 연구의 **기준 정책** 기록 (D421 §2). 측정을 읽기만 한다.

지정된 기준 `[확실]`: **셀 ② — R0 가중치 + 손 관절 목표각 제한 ON**.
`가중치`는 D416 파일럿 3차의 R0(= v5에서 1,024환경 × 1,000반복을 더 돈 판)이고,
`제한`은 D418에서 USD 원본으로 고친 손 14관절 경계다.

왜 이것인가 `[확실]` (D420 §2·§4): 가중치를 고정하고 제한만 켜면 정지 발 이동
중앙값이 0.01932 → **0.01929**(−0.15 %), 0.22 m 회피가 0.38375 → **0.38375**(동일),
낙상이 0.00098 → **0**이 되는 한편 손 토크가 300.00 → **80.00 N·m**, 포화가
0.04616 → **0**, 자르기 뒤 목표 초과량이 7.88706 → **0**이 된다. 곧 **재학습 없이**
손 제어만 정상화된다. R1(자르기 환경에서 재학습)은 회피를 1.6 % 빠르게 하는 대신
정지를 52 %, 복귀를 21 % 나쁘게 했다.

**이것은 실물 G1 적용 승인이 아니다** `[확실]` - §4의 한계를 함께 읽는다.

쓰는 법:

    env -u PYTHONPATH .venv/bin/python scripts/f4_baseline.py --write
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts import f4_joint_limits as jl             # noqa: E402
from src import manifest as mf                        # noqa: E402

OUT = PROJECT_ROOT / "reports" / "f4" / "f4_baseline_policy.json"

#: `[확실]` 기준 정책의 이름. 보고·설정에서 이 이름을 쓴다.
BASELINE_NAME = "r0clip"
BASELINE_LABEL = "R0 + 손 관절 목표각 제한 ON (셀 ②)"
#: `[확실]` 가중치 체크포인트와 그 해시 (D416 학습 기록·D419 등록과 같다).
CHECKPOINT = "runs/f4_pilot3_R0_seed20271101/rsl_rl/model_5998.pt"
CHECKPOINT_SHA256 = "f7d9a189304af84465f1d500d32eba0cffe17ec98c8e0e11ef22813fd6adc9b9"
#: `[확실]` 그 가중치가 어디서 왔는가.
PROVENANCE = {
    "start_checkpoint": "runs/f1_v5_seed20250615/rsl_rl/model_4999.pt",
    "start_sha256": "5e470900223ac9779cda4e9403c2ae25d21f50967176f07ade4776d629bf6573",
    "train_run": "runs/f4_pilot3_R0_seed20271101",
    "train_seed": 20271101,
    "num_envs": 1024, "iterations": 1000,
    "phase": 3,
    "command_plan": ("rel_standing_envs 0.5 · lin_vel_y ±2.0 · lin_vel_x 0~1 · "
                     "ang_vel_z ±1.0 · 재표집 1~3 s · 밀기·외력 없음"),
    "asset_train": "g1_minimal.usd",
    "reward_change_vs_v5": "없음 - R0는 **보상을 바꾸지 않은** 추가 학습이다",
    "registered": "D416 (사전등록) · D417 (결과)",
}
#: `[확실]` 평가 환경. D419/D420이 쓴 그대로다.
EVAL_ENV = {
    "task": "Isaac-Velocity-Rough-G1",
    "mode": "play_mode=True (관측 잡음 꺼짐 · 평균 행동)",
    "asset_eval": "g1.usd",
    "obs_dim": 310, "action_dim": 37,
    "action_scale": 0.5, "use_default_offset": True,
    "segment_envs": 512, "chain_envs": 128,
    "validation_seed": 20261119,
    "final_seed_unused": 20271119,
    "max_vy_m_s": 2.0,
    "stages": ["settle", "stand30", "dodge", "reversal"],
    "clear_distances_m": [0.22, 0.37],
    "physics_dt_s": 0.00125, "policy_dt_s": 0.02,
    "mass_randomisation": "on (몸통 ×[0.8, 1.25] 로그균일 · startup)",
}
#: `[확실]` D420이 실제로 잰 값 (셀 ②, 512환경, 검증 시드 20261119).
MEASURED: dict[str, Any] = {
    "foot_travel_median_m": 0.019287575036287308,
    "foot_travel_p95_m": 0.029644707497209304,
    "foot_travel_mean_m": 0.020070999332347128,
    "runaway_k": 1, "runaway_n": 512,
    "runaway_share": 0.001953125,
    "runaway_upper_95": 0.010826,
    "standstill_reached_fail_rate": 0.001953,
    "airborne_share_of_samples": 1.3102e-05,
    "head_rate_rms_median": 0.0006839,
    "base_speed_median": 0.0002725,
    "first_command_to_2cm_s_median": 0.08875,
    "clear_0p22_s_median": 0.38375,
    "clear_0p37_s_median": 0.50625,
    "reversal_clear_0p22_s_median": 0.9525,
    "recovery_to_standstill_s_median": 1.44,
    "recovery_fail_rate": 0.0,
    "fall_rate": 0.0,
    "command_step_gap_legs_rad": 0.7229434251785278,
    "hand_torque_abs_max_nm": 80.0,
    "hand_saturated_step_share": 0.0,
    "hand_clip_step_share": 0.99992,
    "hand_clip_longest_run_ms": 13300.0,
    "hand_post_clip_excess_max_rad": 0.0,
    "hand_pre_clip_excess_max_rad": 7.95147,
    "hand_raw_action_abs_max": 15.9029,
    "ankle_saturated_step_share": 0.02138,
    "source": ("reports/f4_stand_dodge_R0clip_val20261119.json · "
               "reports/f4_clip_audit_R0clip_s20261119.json"),
}
#: `[확실]` 실물 안전에 대한 한계. **여기서 빼면 안 되는 문장이다** (지시서 §4).
REAL_ROBOT_LIMITS: tuple[dict[str, str], ...] = (
    {"claim": "손 관절 최대 토크 80 N·m",
     "limit": ("**실물 로봇의 안전 수준을 뜻하지 않는다.** 이것은 시뮬레이터 설정의 "
               "`joint_effort_limit`(300 N·m) 아래에서 PD가 낸 값이고, Unitree "
               "Dex3-1의 공식 이상 최대 토크는 0.76~1.498 N·m이다 - 즉 80 N·m은 "
               "공식 값의 **53~105배**다")},
    {"claim": "자르기가 손 토크를 묶는다",
     "limit": ("**최악값은 묶지 못한다.** `τ = 40 × 오차 − 10 × 속도`이고 "
               "`actuator_velocity_limit`이 설정되지 않아 USD의 53.0 rad/s가 "
               "상한이므로 감쇠항만으로 530 N·m까지 간다. 80 N·m은 속도가 작을 때의 "
               "값이다 (D419 실행 전 검증)")},
    {"claim": "손 토크 포화율 0",
     "limit": ("시뮬레이터 상한 300 N·m의 99 %에 닿지 않았다는 뜻이다. **실물 "
               "허용 토크는 확인하지 못했다** `[모름]`")},
    {"claim": "정지·회피·복귀 수치",
     "limit": ("**1시드 · 검증 시드 하나**의 값이다. 시드 간 변동을 재지 않았으므로 "
               "일반적 성능 우월성을 뜻하지 않는다")},
    {"claim": "자르기 뒤 목표 초과량 0",
     "limit": ("**구성상 당연한 결과**다. 정책의 원시 출력은 그대로이고 자르기 전 "
               "초과량은 7.95 rad, \\|raw action\\| 최대는 15.9다 - 정책은 여전히 "
               "한계 밖을 겨눈다")},
    {"claim": "Sim-to-Real",
     "limit": ("**실물 G1 적용을 승인한 것이 아니다.** 실물 관절별 허용 토크·속도, "
               "접촉 모형, 지연이 모두 확인되지 않았다 `[모름]`")},
)
#: `[확실]` 지금은 하지 않는 것 (지시서 §3).
FROZEN: tuple[str, ...] = (
    "R1 추가 PPO 학습 - 하지 않는다 (D420 ㅅ: 셀 ②가 같은 이득을 재학습 없이 준다)",
    "R2~R5 추가 PPO 학습 - 하지 않는다",
    "손 관절 보상(A1·B) 추가 조정 - 당장은 하지 않는다",
    "3시드 본학습 - 승인되지 않았다",
    "실물 로봇 실행·전송 - 하지 않는다",
)
#: `[확실]` 다음 단계의 핵심 목표 (지시서 §5). 지금 값과 함께 적는다.
NEXT_GOALS: tuple[dict[str, Any], ...] = (
    {"goal": "안정 정지", "metric": "foot_travel_median_m · 폭주 비율 · 낙상",
     "now": "0.01929 m · 1/512 (상한 0.0108) · 0",
     "why": "기준 정책의 가장 강한 자리다 - 지켜야 한다"},
    {"goal": "빠른 측면 회피", "metric": "clear_0p22_s · clear_0p37_s · 첫 2 cm",
     "now": "0.38375 s · 0.50625 s · 0.08875 s",
     "why": "연구 목표 0.35 s에 **미달**이다 - 가장 큰 숙제다"},
    {"goal": "방향 반전", "metric": "reversal_clear_0p22_s",
     "now": "0.9525 s", "why": "좌→우 전환 뒤 다시 0.22 m 도달까지"},
    {"goal": "안정 복귀", "metric": "recovery_to_standstill_s · 복귀 실패율",
     "now": "1.44 s · 0", "why": "명령을 끊은 뒤 정지 네 조건으로 돌아오기"},
)
#: `[확실]` 재현 명령. 기준 정책을 다시 재는 최소 절차다.
REPRODUCE: tuple[dict[str, str], ...] = (
    {"step": "① 관절 한계를 USD에서 뽑는다 (GPU 없음)",
     "command": ("env -u PYTHONPATH ~/miniforge3/envs/isaac_env/bin/python "
                 "scripts/f4_joint_limits.py --write")},
    {"step": "② 구간 평가 (정지·회피·반전·복귀 · 512환경)",
     "command": ("OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH "
                 "~/miniforge3/envs/isaac_env/bin/python "
                 "scripts/f4_stand_dodge_eval.py --label R0clip_val20261119 "
                 f"--checkpoint {CHECKPOINT} --max_vy 2.0 --seed 20261119 "
                 "--num_envs 512 --stages settle,stand30,dodge,reversal "
                 "--hand_clip on --train_json "
                 "runs/f4_pilot3_R0_seed20271101/train.json")},
    {"step": "③ 제어 사슬 감사 (손 관절 · 두 동작점 · 128환경)",
     "command": ("OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH "
                 "~/miniforge3/envs/isaac_env/bin/python "
                 "scripts/f4_clip_audit.py --label R0clip "
                 f"--checkpoint {CHECKPOINT} --seed 20261119 --num_envs 128 "
                 "--hand_clip on")},
    {"step": "④ 네 조건 비교 (GPU 없음)",
     "command": ("env -u PYTHONPATH .venv/bin/python "
                 "scripts/f4_pilot3b_compare.py --write")},
    {"step": "⑤ 기준 문서 다시 쓰기 (GPU 없음)",
     "command": ("env -u PYTHONPATH .venv/bin/python scripts/f4_baseline.py "
                 "--write")},
)


def clip_cfg() -> dict[str, list[float]]:
    return jl.load()["hand_clip_cfg"]


def build() -> dict:
    limits = jl.load()
    cfg = limits["hand_clip_cfg"]
    path = PROJECT_ROOT / CHECKPOINT
    sha_now = mf.sha256_file(path) if path.is_file() else None
    joints = {r["name"]: r for r in limits["joints"]}
    untouched = sorted(n for n in joints if n not in cfg)
    return {
        "stage": "f4_baseline_policy",
        "registered": "D421 (후속 운동 제어 연구의 기준 정책 지정)",
        "name": BASELINE_NAME,
        "label": BASELINE_LABEL,
        "designated_by": ("지시서 2026-11-19 'D420 결과에 따른 후속 연구 결정' - "
                          "**시뮬레이션 안에서의 기준 정책**이고 실물 적용 승인이 아니다"),
        "weights": {
            "checkpoint": CHECKPOINT,
            "sha256_registered": CHECKPOINT_SHA256,
            "sha256_now": sha_now,
            "sha256_matches": sha_now == CHECKPOINT_SHA256,
            "provenance": dict(PROVENANCE),
        },
        "joint_limit_setting": {
            "what": "손 14관절의 목표각 제한 (`JointPositionActionCfg.clip`)",
            "where": ("`JointAction.process_actions`가 저울·기본각을 더한 **뒤** "
                      "rad 단위 목표각을 `clamp_`한다 "
                      "(`envs/mdp/actions/joint_actions.py:176-177`)"),
            "source": "reports/f4/f4_joint_limits.json (D418 §1)",
            "rule": ("USD 도 값 → 라디안 → float32 → `nextafter`로 한 눈금 **안쪽**. "
                     "경계가 정확히 0이면 당기지 않는다(네 관절의 기본각이 0이다)"),
            "n_clipped": len(cfg),
            "cfg": {k: list(v) for k, v in cfg.items()},
            "n_untouched": len(untouched),
            "untouched_joints": untouched,
            "residual_excess_rad": jl.residual_excess(cfg, limits["joints"]),
            "bound_problems": jl.rounded_bound_problems(cfg, limits["joints"]),
            "runtime_check": ("평가·학습 스크립트가 `robot.data.joint_pos_limits`와 "
                              "정확히 맞대고 밖이면 멈춘다 "
                              "(`f4_joint_limits.clip_problems_against_sim`)"),
            "measured_evidence": ("자르기 뒤 초과량 **0.0** · 자르기 발생 비율 "
                                  "**0.99992** · 무한 경계 관절 **23개** · PD 전달 "
                                  "검사 최대 차 **0.00e+00 rad** (D420 §1)"),
        },
        "eval_env": dict(EVAL_ENV),
        "measured": dict(MEASURED),
        "real_robot_limits": [dict(r) for r in REAL_ROBOT_LIMITS],
        "frozen": list(FROZEN),
        "next_goals": [dict(g) for g in NEXT_GOALS],
        "reproduce": [dict(r) for r in REPRODUCE],
        "preserved": {
            "d417_verdict": "소급 변경하지 않았다",
            "d403_paper": "손대지 않았다",
            "raw_results": "읽기만 했다 - `results/`에 사본이 있고 444로 잠겨 있다",
            "final_seed": "20271119 미사용",
        },
        "note": ("[확실] 이 파일을 쓰는 동안 시뮬레이션도 학습도 돌리지 않았다. "
                 "수치는 D419/D420이 잰 값을 그대로 옮긴 것이다"),
    }


def baseline_problems(payload: dict) -> list[str]:
    """기준 기록의 흠. 하나라도 걸리면 기준으로 쓰지 않는다."""
    problems: list[str] = []
    w = payload["weights"]
    if not w["sha256_matches"]:
        problems.append(f"체크포인트 SHA-256이 다르다: {w['sha256_now']}")
    limit = payload["joint_limit_setting"]
    if limit["n_clipped"] != 14:
        problems.append(f"자르기가 손 14개가 아니다: {limit['n_clipped']}")
    if limit["n_untouched"] != 23:
        problems.append(f"건드리지 않는 관절이 23개가 아니다: {limit['n_untouched']}")
    if limit["bound_problems"]:
        problems.append(f"경계에 흠이 있다: {limit['bound_problems'][:2]}")
    if max(limit["residual_excess_rad"].values()) != 0.0:
        problems.append("경계 잔차가 0이 아니다")
    env = payload["eval_env"]
    if env["obs_dim"] != 310 or env["action_dim"] != 37:
        problems.append("관측·행동 차원이 바뀌었다")
    if env["final_seed_unused"] == env["validation_seed"]:
        problems.append("검증 시드와 최종 시드가 같다")
    # 실물 안전 한계 문장이 빠지면 안 된다
    text = " ".join(r["limit"] for r in payload["real_robot_limits"])
    for need in ("실물 로봇의 안전 수준을 뜻하지 않는다", "53~105배", "530 N·m",
                 "1시드", "구성상"):
        if need not in text:
            problems.append(f"실물 안전 한계에 '{need}'가 없다")
    if len(payload["next_goals"]) != 4:
        problems.append("다음 단계 목표가 넷이 아니다")
    frozen = " ".join(payload["frozen"])
    for need in ("R1", "R2~R5", "보상", "실물"):
        if need not in frozen:
            problems.append(f"하지 않을 것에 '{need}'가 없다")
    if not payload["reproduce"]:
        problems.append("재현 명령이 없다")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args(argv)
    payload = build()
    problems = baseline_problems(payload)

    print(f"기준 정책: **{payload['label']}** (`{payload['name']}`)")
    w = payload["weights"]
    print(f"  체크포인트 {w['checkpoint']}")
    print(f"  SHA-256 {w['sha256_now']}")
    print(f"  일치 {w['sha256_matches']} · 출발 {w['provenance']['start_checkpoint']}")
    limit = payload["joint_limit_setting"]
    print(f"\n관절 제한: 손 {limit['n_clipped']}개 · 건드리지 않는 관절 "
          f"{limit['n_untouched']}개 · 잔차 "
          f"{max(limit['residual_excess_rad'].values()):.1e} rad")
    print(f"  측정 증거: {limit['measured_evidence']}")
    m = payload["measured"]
    print(f"\n측정 (512환경 · 검증 시드 {payload['eval_env']['validation_seed']})")
    print(f"  정지 발 이동 중앙값 {m['foot_travel_median_m']:.5f} m · p95 "
          f"{m['foot_travel_p95_m']:.5f} · 폭주 {m['runaway_k']}/{m['runaway_n']} "
          f"(상한 {m['runaway_upper_95']:.4f})")
    print(f"  0.22 m {m['clear_0p22_s_median']} s · 0.37 m "
          f"{m['clear_0p37_s_median']} s · 첫 2 cm "
          f"{m['first_command_to_2cm_s_median']} s")
    print(f"  반전 {m['reversal_clear_0p22_s_median']} s · 복귀 "
          f"{m['recovery_to_standstill_s_median']} s (실패 {m['recovery_fail_rate']}) · "
          f"낙상 {m['fall_rate']}")
    print(f"  손 토크 최대 {m['hand_torque_abs_max_nm']} N·m · 포화 "
          f"{m['hand_saturated_step_share']} · 자르기 뒤 초과량 "
          f"{m['hand_post_clip_excess_max_rad']}")
    print("\n다음 단계 목표")
    for g in payload["next_goals"]:
        print(f"  {g['goal']:10} {g['now']:38} ({g['metric']})")
    print("\n지금은 하지 않는 것")
    for line in payload["frozen"]:
        print(f"  - {line}")
    print("\n실물 안전에 대한 한계")
    for row in payload["real_robot_limits"]:
        print(f"  [{row['claim']}] {row['limit'][:96]}…")
    if problems:
        print("\n기준 기록에 흠이 있다:")
        for line in problems:
            print(f"  - {line}")
        return 1
    if args.write:
        OUT.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                       encoding="utf-8")
        print(f"\n[f4] -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

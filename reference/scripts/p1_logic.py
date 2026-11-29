"""P-1 (T04·T05·T06)의 판정 규칙. Isaac을 불러오지 않는다.

시뮬레이터를 띄우는 쪽(`scripts/p1_env_check.py`)과 **판정**을 갈라 둔 이유는, 판정
규칙만은 저장소의 venv에서 시험할 수 있게 하기 위해서다(`tests/test_p1_logic.py`).
합격 기준은 `docs/e1_prestages.md` 1절에 적은 것과 같다.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

#: 넘어짐 판정은 환경 자신의 종료 조건을 쓴다. G1에서는 `torso_link` 접촉 > 1.0 N
#: (`core/velocity/config/g1/rough_env_cfg.py:139`) `[확실]`.
FALL_TERMINATION = "base_contact"


#: 진단 요인 기록 (D42). `rel_standing_envs=1.0`이면 명령은 heading과 무관하게 0이다.
HEADING_FACTOR_NOTE = (
    "[확실] `_update_command`가 heading으로 ang_vel을 계산한 뒤 **정지 환경의 명령을 0으로 "
    "덮는다**(`isaaclab/envs/mdp/commands/velocity_command.py:196`). 따라서 heading_command "
    "요인은 명령 경로로 아무것도 바꾸지 못하고, 재표집 때 난수를 더 뽑아 **난수 흐름만** "
    "달라진다. 두 수준의 차이는 실행 간 분산의 추정치로 읽는다."
)


def zero_velocity_commands(env_cfg: Any, keep_heading: bool = False) -> Any:
    """속도 명령을 0으로 고정한다 (T05: 무외력 정지 유지).

    범위를 0으로 두는 것만으로는 부족하다. 명령 항이 `rel_standing_envs`로 "정지
    환경"을 따로 다루므로(기본 2 %) 전부 정지로 바꾸고, 방향(heading) 추종도 끈다.
    설정 구조가 바뀌면 조용히 0이 아닌 명령으로 도는 것보다 `AttributeError`로 멈춘다.
    """
    command = env_cfg.commands.base_velocity
    command.ranges.lin_vel_x = (0.0, 0.0)
    command.ranges.lin_vel_y = (0.0, 0.0)
    command.ranges.ang_vel_z = (0.0, 0.0)
    command.rel_standing_envs = 1.0
    if keep_heading:
        # 학습과 같은 heading 설정을 그대로 둔다 (진단 요인의 한 수준, D42)
        return env_cfg
    command.ranges.heading = (0.0, 0.0)
    command.heading_command = False
    return env_cfg


def throughput(n_envs: int, n_steps: int, elapsed_s: float,
               step_dt: float | None = None) -> dict[str, Any]:
    """벽시계 처리량 (사용자 지시: P-1b에서 env-step/s를 측정해 기록)."""
    env_steps = int(n_envs) * int(n_steps)
    out: dict[str, Any] = {
        "n_envs": int(n_envs), "n_steps": int(n_steps), "elapsed_s": float(elapsed_s),
        "env_steps": env_steps,
        "env_steps_per_s": env_steps / float(elapsed_s) if elapsed_s else float("nan"),
        "policy_steps_per_s": int(n_steps) / float(elapsed_s) if elapsed_s else float("nan"),
        "simulated_s": None, "realtime_factor": None,
    }
    if step_dt:
        out["simulated_s"] = int(n_steps) * float(step_dt)
        out["realtime_factor"] = out["simulated_s"] / float(elapsed_s) if elapsed_s else None
    return out


def stand_verdict(n_terminated: int, n_envs: int) -> dict[str, Any]:
    """T05: 종료 0건만 통과. 0건이면 참 확률의 95 % 상한을 함께 적는다."""
    n_terminated, n_envs = int(n_terminated), int(n_envs)
    out = {"n_terminated": n_terminated, "n_envs": n_envs,
           "rate": n_terminated / n_envs if n_envs else float("nan"),
           "passed": n_terminated == 0, "upper_95": None}
    if n_terminated == 0 and n_envs:
        # 0건 관측 시 참 확률의 단측 95 % 상한 (이항) `[확실]`
        out["upper_95"] = 1 - 0.05 ** (1 / n_envs)
    return out


def classify_stand_failure(evidence: Mapping[str, Any]) -> dict[str, Any]:
    """T05가 실패했을 때 **원인 분류만** 한다 (사용자 지시: 고치지 않고 멈춘다).

    규칙:
      - 관측·동작 차원이 다르면 **정책 비호환** `[확실]` (불러온 정책이 이 환경의 것이 아니다)
      - 차원이 같은데 **거의 즉시 전부** 넘어지면 **환경 설정** `[추정]`
        (자세·지형·물리 설정 쪽. 학습된 정책이 1-2스텝에 전부 넘어지지는 않는다)
      - 그 밖에는 **가르지 못함** `[불확실]` - 증거만 적는다
    """
    obs_match = int(evidence["obs_dim_env"]) == int(evidence["obs_dim_policy"])
    act_match = int(evidence["action_dim_env"]) == int(evidence["action_dim_policy"])
    first = evidence.get("first_termination_step")
    n_terminated = int(evidence.get("n_terminated", 0))
    steps = int(evidence.get("policy_steps", 0) or 0)
    base = {"증거": dict(evidence)}
    if not (obs_match and act_match):
        return base | {"cause": "정책 비호환", "confidence": "[확실]",
                       "note": "관측 또는 동작 차원이 환경과 다르다"}
    nearly_all = steps and n_terminated >= 0.9 * int(evidence.get("n_envs", n_terminated) or n_terminated)
    if first is not None and int(first) <= 5 and (nearly_all or n_terminated > 1):
        return base | {"cause": "환경 설정", "confidence": "[추정]",
                       "note": "차원은 맞는데 시작 직후 대부분이 종료됐다"}
    return base | {"cause": "가르지 못함", "confidence": "[불확실]",
                   "note": "차원은 맞고 종료가 즉시도 전부도 아니다 - 더 볼 것이 필요하다"}


def alignment_verdict(event_times_s: Mapping[str, float | None], fps: float,
                      streams: Sequence[str] = ("camera", "joint", "contact")) -> dict[str, Any]:
    """T06: 세 스트림이 같은 사건을 **1 카메라 프레임 안**에서 보는지.

    한 스트림이라도 비면 통과로 적지 않는다 (규칙 5).
    """
    missing = [s for s in streams if event_times_s.get(s) is None]
    tolerance = 1.0 / float(fps)
    times = [float(event_times_s[s]) for s in streams if event_times_s.get(s) is not None]
    gap = (max(times) - min(times)) if len(times) > 1 else None
    return {"event_times_s": {s: event_times_s.get(s) for s in streams},
            "missing": missing, "max_gap_s": gap, "tolerance_s": tolerance,
            "passed": bool(not missing and gap is not None and gap <= tolerance + 1e-12)}


def resolve_checkpoint(override, default):
    """`--checkpoint` 인자를 경로로 바꾼다. 문자열을 그대로 쓰면 `.exists()`에서 죽는다."""
    from pathlib import Path

    return Path(override) if override else Path(default)

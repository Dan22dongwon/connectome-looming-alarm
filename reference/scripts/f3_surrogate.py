"""대리 신호 표집기 (D164: **클립 묶음 표집**) - ②③④⑥⑦의 학습 입력.

왜 대리 신호인가 `[확실]`: 회로는 프레임당 4.9 ms이므로 256환경 × 600 it 학습에서
매 스텝 돌릴 수 없다(D90). 그래서 **측정된 감지기 성질**을 흉내 내는 신호를 끼우고,
**폐루프 평가에서만** 실제 회로를 돌려 그 차이를 보고한다(D154 조건 4).

표집 규칙 (D164, 사용자 승인 2026-10-22):

1. 에피소드마다 **측정된 클립 하나를 통째로** 뽑아 (경보 여부 · 경보 시점 · 방향
   맞음/틀림)을 복사한다 → **성분 간 상관이 보존된다**. 성분을 독립으로 뽑으면 ④에서
   공동값과 0.081 어긋난다(D161).
2. 경보는 **켜지면 끝까지** 유지한다 (측정 쪽 판독도 첫 교차 시각만 쓴다, D129).
3. **방향 오류는 에피소드당 한 번** 뽑는다 (스텝마다 뒤집으면 정책이 평균을 내어
   실제보다 쉬운 문제가 된다).
4. 헛경보는 창 확률 p를 **스텝 위험률** `1 − (1 − p)^(1/프레임)`로 환산해 공 없는
   에피소드와 **발사 전 구간**에 적용한다.
5. **이동 상태는 정책의 최근 명령**이 정한다 (많이 움직이면 헛경보가 늘어난다, D123).
6. **일치 결합에서는 방위 부호가 곧 맞을 쪽**이므로 "맞을 쪽" 오류를 따로 넣지 않는다
   (D121·D111).

대리 신호는 **설계상 환경의 참값(방위)을 읽어 측정된 오류를 입힌다** - 감지기가 아니라
감지기의 **대역**이다(규칙 3은 감지기에 적용된다). 그 대가는 폐루프 평가가 검사한다.

재료는 `scripts/f3_detect.py --dump-clips`가 만드는 클립별 기록이고, 판독은 **주 판독**
(dev 적합 해독기를 로봇 캡처에 적용, D162)이다.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent

#: 측정한 이동 상태와 그 명령 L1 구간 (`scripts/f3_capture.py: MOVEMENT_STATES`)
MOVEMENT_STATES = {"still": (0.0, 0.0), "slow": (0.1, 0.5), "fast": (0.5, 1.5)}
#: 헛경보를 잰 창의 프레임 수 (클립 창 0.9 s × 50 fps, `f3_capture` manifest)
FALSE_ALARM_WINDOW_FRAMES = 45


def movement_state_for(command_l1: float) -> str:
    """최근 명령 L1 → 측정한 이동 상태 (구간 밖이면 가장 가까운 상태)."""
    value = float(command_l1)
    if value <= 0.05:
        return "still"
    best, best_distance = "still", float("inf")
    for state, (low, high) in MOVEMENT_STATES.items():
        distance = 0.0 if low <= value <= high else min(abs(value - low),
                                                        abs(value - high))
        if distance < best_distance:
            best, best_distance = state, distance
    return best


def false_alarm_hazard(p_window: float,
                       frames: int = FALSE_ALARM_WINDOW_FRAMES) -> float:
    """창 확률 p(= 그 창에서 한 번 이상 울릴 확률) → **스텝 위험률** (D164 규칙 4)."""
    p = float(p_window)
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    return 1.0 - (1.0 - p) ** (1.0 / max(1, int(frames)))


def split_table(rows: Sequence[Mapping[str, Any]], detector: str) -> dict:
    """클립 기록 → 이동 상태별 (공 클립 묶음, 무공 헛경보율)."""
    ball: dict[str, list] = {state: [] for state in MOVEMENT_STATES}
    null: dict[str, dict] = {state: {"n": 0, "fa": 0} for state in MOVEMENT_STATES}
    for row in rows:
        if str(row.get("detector")) != detector:
            continue
        state = str(row.get("movement_state", "still"))
        if state not in ball:
            ball[state], null[state] = [], {"n": 0, "fa": 0}
        if bool(row.get("has_ball")):
            ball[state].append({"clip_id": row.get("clip_id"),
                                "alarmed": bool(row.get("alarmed")),
                                "remaining_s": row.get("remaining_s"),
                                "direction_correct": bool(row.get("direction_correct"))})
        else:
            null[state]["n"] += 1
            null[state]["fa"] += 1 if bool(row.get("alarmed")) else 0
    rates = {state: (bucket["fa"] / bucket["n"] if bucket["n"] else 0.0)
             for state, bucket in null.items()}
    # 헛경보가 **어느 쪽**을 가리켰나 (측정된 분포). 없으면 무작위로 떨어진다.
    sides: dict[str, list] = {state: [] for state in null}
    for row in rows:
        if (str(row.get("detector")) == detector and not bool(row.get("has_ball"))
                and bool(row.get("alarmed"))
                and row.get("false_alarm_side") is not None):
            sides.setdefault(str(row.get("movement_state", "still")), []).append(
                float(row["false_alarm_side"]))
    side_bias = {state: (round(sum(1 for v in values if v > 0) / len(values), 4)
                         if values else None)
                 for state, values in sides.items()}
    return {"detector": detector, "ball": ball, "null": null,
            "false_alarm_rate": rates,
            "false_alarm_sides": sides,
            "false_alarm_side_plus_share": side_bias,
            "hazard": {state: false_alarm_hazard(rate) for state, rate in rates.items()}}


def draw_episode(rng, table: Mapping[str, Any], state: str) -> dict:
    """공 있는 에피소드 하나의 계획: **클립 하나를 통째로** 뽑는다 (D164 규칙 1)."""
    pool = table["ball"].get(state) or []
    if not pool:
        # 그 이동 상태의 클립이 없으면 전체에서 뽑고 그 사실을 적는다 (규칙 5)
        pool = [clip for clips in table["ball"].values() for clip in clips]
        fallback = True
    else:
        fallback = False
    if not pool:
        return {"alarmed": False, "remaining_s": None, "direction_correct": False,
                "clip_id": None, "state_fallback": fallback, "empty_pool": True}
    clip = pool[int(rng.integers(len(pool)))]
    return {**clip, "state_fallback": fallback, "empty_pool": False}


def alarm_step(plan: Mapping[str, Any], launch_step: int, flight_steps: int,
               fps: float) -> int | None:
    """계획의 남는 시간 → **경보가 켜지는 스텝** (없으면 None).

    남는 시간이 비행 시간보다 길면 **발사 스텝**으로 자른다(그보다 이를 수 없다).
    """
    if not plan.get("alarmed") or plan.get("remaining_s") is None:
        return None
    arrival = int(launch_step) + int(flight_steps)
    step = arrival - int(round(float(plan["remaining_s"]) * float(fps)))
    return max(int(launch_step), min(arrival, step))


def load_table(path, detector: str) -> dict:
    """클립 기록 파일에서 한 감지기의 표를 만든다."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return split_table(payload.get("rows", []), detector)


def surrogate_signal(table: Mapping[str, Any], *, seed: int, fps: float = 50.0,
                     frontal_deg: float = 5.0):
    """`DodgeVecEnv`에 끼울 `signal_fn`을 만든다 (D164).

    에피소드 경계는 환경의 스텝 카운터가 되돌아가는 것으로 알아내고, **그때 한 번**
    계획을 뽑는다(스텝마다 난수를 뽑지 않는다 = 같은 씨앗이면 같은 실행).
    """
    import numpy as np

    state: dict[str, Any] = {"plans": {}, "last_step": {}, "alarm_on": {},
                             "episode": {}, "rngs": {}}

    def signal_fn(env, step: int):
        torch = env._torch
        n = int(env.num_envs)
        alarm = torch.zeros(n, device=env.device)
        direction = torch.zeros((n, 2), device=env.device)
        steps = [int(v) for v in env.episode_length_buf]
        for e in range(n):
            if e not in state["rngs"]:
                state["rngs"][e] = np.random.default_rng((int(seed), e, 0))
                state["episode"][e] = 0
            # 에피소드 경계: 스텝 카운터가 늘지 않았다
            if steps[e] <= state["last_step"].get(e, -1):
                state["episode"][e] = state["episode"].get(e, 0) + 1
                state["rngs"][e] = np.random.default_rng(
                    (int(seed), e, int(state["episode"][e])))
                state["plans"].pop(e, None)
                state["alarm_on"][e] = False
            state["last_step"][e] = steps[e]
            rng = state["rngs"][e]
            bearing = float(env.bearing[e])
            has_ball = bool(env.has_ball[e])
            movement = movement_state_for(float(env.last_action[e].abs().sum())
                                          if hasattr(env, "last_action") else 0.0)
            if e not in state["plans"]:
                state["plans"][e] = (draw_episode(rng, table, movement) if has_ball
                                     else {"alarmed": False, "remaining_s": None,
                                           "direction_correct": False})
                # 헛경보의 쪽: **측정된 분포**에서 뽑는다(없으면 무작위) - 폐루프의
                # 헛경보는 로봇의 움직임과 상관이 있을 수 있어 무작위 가정은
                # 실제보다 쉬운 문제를 만든다(D160 기준 (나)에서 드러났다)
                measured = (table.get("false_alarm_sides") or {}).get(movement) or []
                state["plans"][e]["false_direction"] = (
                    float(measured[int(rng.integers(len(measured)))]) if measured
                    else (1.0 if rng.random() < 0.5 else -1.0))
            plan = state["plans"][e]
            launched = bool(env.launched[e])
            on = bool(state["alarm_on"].get(e, False))
            if not on:
                if has_ball and launched:
                    when = alarm_step(plan, int(env.launch_step[e]),
                                      int(env.flight_steps), fps)
                    if when is not None and steps[e] >= when:
                        on = True
                        plan["kind"] = "true"
                if not on:
                    # 발사 전·공 없음: 헛경보만 (스텝 위험률, D164 규칙 4)
                    hazard = float(table["hazard"].get(movement, 0.0))
                    if hazard > 0.0 and rng.random() < hazard:
                        on = True
                        plan["kind"] = "false"
                state["alarm_on"][e] = on
            if not on:
                continue
            alarm[e] = 1.0
            # 방향은 **쪽만** 준다: `(0, ±1)` (D166). 사전 등록한 방향 해독기는 이진
            # 분류이므로 각도를 내놓지 않는다 - 대리 신호가 참 방위의 **크기**를 주면
            # 실제 감지기보다 많은 정보를 주게 된다. ①(정답)만 (cos, sin)을 받는다.
            if plan.get("kind") == "false":
                side = float(plan["false_direction"])      # 공이 없다 - 쪽은 우연
            elif abs(bearing) < frontal_deg:
                # 정면 띠: 화면으로 알 수 없다 (D112) - 뽑힌 부호를 그대로 둔다
                side = float(plan["false_direction"])
            else:
                flip = 1.0 if plan.get("direction_correct") else -1.0
                side = flip * (1.0 if bearing > 0 else -1.0)
            direction[e, 0] = 0.0
            direction[e, 1] = float(side)
            _ = np
        return alarm, direction

    signal_fn.state = state                     # 시험·보고용
    return signal_fn


# ------------------------------------------------------------------ #
# 간격 가르기 — 성분을 하나씩 꺼 본다 (D160 기준 (나)가 걸렸을 때)
# ------------------------------------------------------------------ #
VARIANTS = ("full", "no_fa", "perfect_direction", "no_miss")


def variant(table: Mapping[str, Any], name: str) -> dict:
    """대리 표의 **성분 하나만** 바꾼 표. 대리와 폐루프의 간격이 어디서 오는지 가른다.

    - `full`             : 측정된 그대로
    - `no_fa`            : 헛경보를 끈다
    - `perfect_direction`: 방향 오류를 없앤다
    - `no_miss`          : 누락을 없앤다 (경보가 난 클립의 시점 분포에서 채운다)

    **진단용이고 학습에 쓰지 않는다** - 학습은 `full`이다(D164).
    """
    import copy

    if name not in VARIANTS:
        raise ValueError(f"모르는 변형: {name!r} (쓸 수 있는 것: {VARIANTS})")
    out = copy.deepcopy(dict(table))
    if name == "full":
        return out
    if name == "no_fa":
        out["hazard"] = {state: 0.0 for state in out.get("hazard", {})}
        return out
    if name == "perfect_direction":
        for clips in out["ball"].values():
            for clip in clips:
                clip["direction_correct"] = True
        return out
    leads = [clip["remaining_s"] for clips in out["ball"].values() for clip in clips
             if clip.get("alarmed") and clip.get("remaining_s") is not None]
    filler = sorted(leads)[len(leads) // 2] if leads else None
    for clips in out["ball"].values():
        for clip in clips:
            if not clip.get("alarmed"):
                clip["alarmed"] = True
                clip["remaining_s"] = filler
                clip["filled_from_median"] = True
    return out

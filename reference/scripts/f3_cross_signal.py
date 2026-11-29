"""P0-5 (D399) **경보 × 방향 2 × 2 교차 통제** — 신규 팔 X2 · X3.

무엇을 가르려는가 `[확실]`: 3.10.5·3.10.6이 연 물음이다 — ⑥(원래 GF 배선)의 회피
이득이 **경보 시점**에서 오는가 **방향 판독**에서 오는가. ⑧(좌우 전용 기준선)은 두
축이 **함께** 다르고((ㄱ) 각크기 임계 대 해독기 확률 (ㄴ) 덩어리 방위 대 회로 방위),
(g)(입력량 보존 교차)는 선행이 ⑥과 거의 같아 시점을 흔들지 않는다. 그래서 두 축을
**교차**시킨 팔 둘을 새로 돌린다.

    경보 \\ 방향 | GF 방향        | 좌우 전용 방향
    GF 경보      | ⑥ (기존)       | **X2** (신규)
    좌우 전용    | **X3** (신규)   | ⑧ (기존)

**재생이 아니다** `[확실]`: 두 팔 모두 폐루프 **그 순간의 프레임**에서 두 판독을
**함께** 돌리고 경보와 쪽만 교차시킨다. 지난 실행의 경보 시각을 틀어 넣지 않는다 —
경보가 바뀌면 로봇이 달리 움직이고 카메라가 보는 것도 달라지므로, 재생은 2 × 2가
묻는 것을 묻지 못한다(지시 2.2).

**두 판독은 각자의 등록된 보정을 그대로 쓴다** `[확실]`: GF 경보는 등록 보정
(`f3_alarm_timing_coincide.json`)의 해독기 확률 임계, 좌우 전용 경보는 P0-2에서
보정한 각크기 임계(4.136507°)다. 새 보정은 하지 않는다 — 그래야 교차 팔의 한 축이
부모 팔의 그 축과 **같은 신호**다.

**방향은 상대의 래치와 무관하게 읽는다** `[확실]`: 방향 판독은 매 스텝 돌아가고
(`_side`), 정책에 나가는 것은 **경보 쪽 팔이 래치된 뒤**의 값이다. 그래서 X3는
"⑧의 시점에 ⑥의 방향"이고 X2는 "⑥의 시점에 ⑧의 방향"이다.

**해석의 한계를 함께 적는다** `[확실]`: 신호를 바꾸면 경보 분포뿐 아니라 그 뒤의
**로봇 상태**(자세·속도·남은 거리)까지 달라진다. 그래서 2 × 2의 칸 차이는 "그 축을
바꿨을 때 이 과제에서 생기는 차이"이고 "그 축이 회피를 만든다"가 아니다.
"""

from __future__ import annotations

from typing import Any, Mapping

#: 신규 팔의 규약 (D399 등록 — 실행 전 커밋). 이름을 바꾸면 결과 파일과 어긋난다.
CROSS_ARMS: Mapping[str, dict] = {
    "x2_gf_alarm_side_dir": {
        "alarm_from": "circuit_gf",
        "direction_from": "camera_side",
        "label": "X2: 경보 = ⑥ GF · 방향 = ⑧ 좌우 전용",
        "parent_alarm": "⑥",
        "parent_direction": "⑧",
    },
    "x3_side_alarm_gf_dir": {
        "alarm_from": "camera_side",
        "direction_from": "circuit_gf",
        "label": "X3: 경보 = ⑧ 좌우 전용 · 방향 = ⑥ GF",
        "parent_alarm": "⑧",
        "parent_direction": "⑥",
    },
}
ARMS = tuple(CROSS_ARMS)
#: 2 × 2의 네 칸 (기존 둘 + 신규 둘). 분석 코드가 이 하나를 본다.
FACTORIAL = {
    ("circuit_gf", "circuit_gf"): "circuit_gf",
    ("circuit_gf", "camera_side"): "x2_gf_alarm_side_dir",
    ("camera_side", "circuit_gf"): "x3_side_alarm_gf_dir",
    ("camera_side", "camera_side"): "camera_side",
}


def is_cross(detector: str) -> bool:
    """이 이름이 교차 팔인가."""
    return str(detector) in CROSS_ARMS


def sources(detector: str) -> tuple[str, str]:
    """(경보를 주는 판독, 방향을 주는 판독). 모르는 이름이면 멈춘다 (규칙 2)."""
    arm = CROSS_ARMS.get(str(detector))
    if arm is None:
        raise SystemExit(f"모르는 교차 팔: {detector!r} (후보 {ARMS})")
    return arm["alarm_from"], arm["direction_from"]


class CrossSignal:
    """두 판독을 **같은 프레임**에서 돌리고 경보 · 쪽을 교차시킨다.

    `alarm_signal`·`direction_signal`은 `ClosedLoopSignal`과 같은 규약이면 된다
    (`__call__(env, step) -> (alarm, direction)` · `reset_envs` · `_side` ·
    `last_diagnostics`). 시험은 가짜 두 개로 돌린다 — Isaac도 Brian2도 필요 없다.
    """

    def __init__(self, arm: str, alarm_signal: Any, direction_signal: Any, *,
                 n_envs: int) -> None:
        self.arm = str(arm)
        if self.arm not in CROSS_ARMS:
            raise SystemExit(f"모르는 교차 팔: {arm!r} (후보 {ARMS})")
        self.spec = dict(CROSS_ARMS[self.arm])
        self.alarm_signal = alarm_signal
        self.direction_signal = direction_signal
        self.n_envs = int(n_envs)
        self.detector = self.arm
        self.last_diagnostics: dict = {}
        self.counters = {"steps": 0}

    # -------------------------------------------------------------- #
    def reset_envs(self, env_ids, episode: int = 0) -> None:
        """두 판독을 **함께** 비운다 — 하나만 비우면 다음 에피소드가 섞인다."""
        self.alarm_signal.reset_envs(env_ids, episode=episode)
        self.direction_signal.reset_envs(env_ids, episode=episode)

    # -------------------------------------------------------------- #
    def alarmed_this_episode(self, env_id: int) -> bool:
        """경보는 **경보 쪽 판독**의 것이다 (녹화 칸 판정, D179)."""
        return bool(self.alarm_signal.alarmed_this_episode(int(env_id)))

    # -------------------------------------------------------------- #
    def __call__(self, env, step: int):
        """두 판독을 같은 스텝에 돌리고 (경보 A, 쪽 B)를 돌려준다."""
        torch = env._torch
        alarm, _unused_direction = self.alarm_signal(env, step)
        _other_alarm, _other_direction = self.direction_signal(env, step)
        self.counters["steps"] += 1
        #: 쪽은 방향 판독의 **안쪽 값**이다 — 그 판독이 스스로 래치했는지와 무관하다.
        #: (상대의 래치를 거치면 "그 판독의 경보"가 섞여 2 × 2가 아니게 된다.)
        side = [float(v) for v in self.direction_signal._side]
        direction = torch.zeros((self.n_envs, 2), device=env.device)
        for e in range(self.n_envs):
            if float(alarm[e]) <= 0.0:
                continue
            direction[e, 1] = side[e]
        alarm_diag = dict(getattr(self.alarm_signal, "last_diagnostics", {}) or {})
        dir_diag = dict(getattr(self.direction_signal, "last_diagnostics", {}) or {})
        #: 진단은 **경보 쪽**을 바탕으로 적고, 쪽만 교차한 값으로 덮는다. 회로가
        #: 방향 쪽에만 있으면 세포 값은 그쪽에서 가져온다 — 비어 있는 블록을
        #: 0으로 메우지 않는다 (규칙 5).
        merged = dict(alarm_diag)
        for key in ("cell_left", "cell_right"):
            if not _has_values(merged.get(key)) and _has_values(dir_diag.get(key)):
                merged[key] = dir_diag[key]
        merged["side"] = [round(float(direction[e, 1]), 3)
                          for e in range(self.n_envs)]
        merged["side_source_raw"] = [round(v, 3) for v in side]
        self.last_diagnostics = merged
        return alarm, direction

    # -------------------------------------------------------------- #
    def report(self) -> dict:
        """실행에 적는 진단 — 어느 축이 어디서 왔는지 숨기지 않는다."""
        return {
            "detector": self.arm,
            "cross_arm": self.spec,
            "registered": "D399 (P0-5, 실행 전 커밋)",
            "alarm_source": self.alarm_signal.report(),
            "direction_source": self.direction_signal.report(),
            "note": "[확실] 두 판독을 같은 프레임에서 함께 돌리고 경보는 "
                    "alarm_source, 쪽은 direction_source의 안쪽 값을 쓴다. "
                    "지난 실행의 경보 시각을 재생하지 않는다",
            "counters": dict(self.counters),
        }


def _has_values(block) -> bool:
    """진단 블록에 쓸 값이 하나라도 있나 (전부 None·NaN이면 비어 있다)."""
    if not block:
        return False
    for value in block:
        if value is None:
            continue
        try:
            if value != value:                       # NaN
                continue
        except TypeError:
            pass
        return True
    return False

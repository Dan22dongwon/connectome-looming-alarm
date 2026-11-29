"""(c)2 **신호 바꿔치기** 팔 A·B·C (D216, 학습 없음).

왜 여기 있는가 `[확실]` (CLAUDE.md 규칙 3): 팔 A와 C는 **정답**(공의 방위 ·
발사 시각)을 신호로 넣는다. OracleTruth 성격의 값을 읽어도 되는 패키지는
`src/eval/`뿐이므로 이 모듈이 그 경계 안에 있다. **감지기 쪽 코드는 건드리지
않는다** - 감지기 작업자는 프레임만 받고(`scripts/f3_detector_worker.py`),
바꿔치기는 Isaac 쪽에서 작업자의 답을 **받은 뒤에** 일어난다.

**팔 (D216이 실행 전에 커밋)**:

- **A** 경보 시점 = 섞기 GF(실현 **s3**) · 방향 = **정답 쪽**
- **B** 경보 시점 = 진짜 GF · 방향 = **무작위**(에피소드당 한 번, 시드 고정)
- **C** 경보 시점 = **정답**(발사 시각 기준) · 방향 = 진짜 GF 판독

**가설 (결과 전 커밋)** `[추정]`: A ≈ ⑥ 이고 B ≈ 섞기 GF → "배선의 이득은 주로
좌우 분리(방향)에서 온다". C는 **시점의 상한**을 준다. 어느 쪽이든 그대로 보고한다.

**C의 '정답 시점'은 발사 순간이다** `[확실]`: 더 이르게는 할 수 없다 - 공이
아직 없다. 공 없는 에피소드에서는 경보를 **걸지 않는다**(헛경보 0). 그래서 C는
"물리적으로 가능한 가장 이른 경보"이고 시점의 상한이다.

**바꿔치기한 값이 기록에 남는다** `[확실]`: 경보 줄의 `reported_side`·
`direction_correct`는 **건네진** 신호로 적힌다 - 안쪽 판독의 값이 아니다.
그래야 회피율과 방향 정답률이 같은 신호를 가리킨다.
"""

from __future__ import annotations

from typing import Any, Sequence

#: 팔마다 **안쪽 판독이 무엇이어야 하는가** (D216의 등록 - 다른 판독으로 돌리면 멈춘다)
ARM_INNER_READOUT = {
    "A": "circuit_shuffled_gf_s3",
    "B": "circuit_gf",
    "C": "circuit_gf",
}
ARM_LABEL = {
    "A": "A: 경보 시점 = 섞기 GF(s3) · 방향 = 정답 쪽",
    "B": "B: 경보 시점 = 진짜 GF · 방향 = 무작위 (에피소드당 1회)",
    "C": "C: 경보 시점 = 정답 (발사 시각 기준) · 방향 = 진짜 GF 판독",
}
#: 팔마다 **무엇을 정답으로 넣는가** - 보고서에 그대로 적는다 (규칙 3 경계 명시)
ARM_TRUTH = {
    "A": "방향 (정답 쪽 = `bearing_deg`의 부호)",
    "B": "없다 - 무작위 쪽이다 (정답을 읽지 않는다)",
    "C": "경보 시점 (발사 시각 = `launched`)",
}
ARMS = tuple(sorted(ARM_INNER_READOUT))


class SignalSwap:
    """작업자의 답(경보·쪽)을 팔의 규약대로 바꿔치기한다.

    `apply`는 `(alarm, side)`를 **그대로 길이 `n_envs`인 실수 배열**로 받고
    같은 꼴로 돌려준다. 바꾸지 않는 쪽은 **손대지 않는다**.
    """

    def __init__(self, arm: str, *, n_envs: int, seed: int = 20271101) -> None:
        import random

        arm = str(arm).upper()
        if arm not in ARM_INNER_READOUT:
            raise ValueError(f"모르는 팔: {arm!r} (후보 {ARMS})")
        self.arm = arm
        self.n_envs = int(n_envs)
        self.seed = int(seed)
        self._rng = random.Random(self.seed)
        self._last_step = [-1] * self.n_envs
        #: 팔 B의 **에피소드당 한 번** 뽑는 쪽. 0은 "아직 안 뽑았다"다.
        self._drawn_side = [0.0] * self.n_envs
        self.counters = {"episodes": 0, "steps": 0, "alarm_overridden": 0,
                         "side_overridden": 0, "draws": 0}

    # ------------------------------------------------------------------ #
    def expects_readout(self) -> str:
        return ARM_INNER_READOUT[self.arm]

    def _episode_boundaries(self, steps: Sequence[int]) -> list[int]:
        """에피소드가 되돌아간 환경 번호. `WorkerSignal`과 **같은 방식**이다."""
        out = []
        for index in range(self.n_envs):
            now = int(steps[index]) if index < len(steps) else 0
            if now <= self._last_step[index]:
                out.append(index)
            self._last_step[index] = now
        return out

    def apply(self, env, steps: Sequence[int], alarm, side):
        """팔의 규약대로 바꿔치기한 `(alarm, side)`를 돌려준다."""
        import numpy as np

        alarm = np.array(alarm, dtype=np.float32, copy=True)
        side = np.array(side, dtype=np.float32, copy=True)
        self.counters["steps"] += 1
        for index in self._episode_boundaries(steps):
            self.counters["episodes"] += 1
            self._drawn_side[index] = 0.0            # 새 에피소드 - 다시 뽑는다

        has_ball = [bool(v) for v in getattr(env, "has_ball",
                                             [False] * self.n_envs)]
        launched = [bool(v) for v in getattr(env, "launched",
                                             [False] * self.n_envs)]
        bearing = [float(v) for v in getattr(env, "bearing",
                                             [0.0] * self.n_envs)]

        for index in range(self.n_envs):
            if self.arm == "A":
                # 정답 쪽. 공이 없으면 쪽이 없다 - 0으로 둔다(규칙 5: 꾸미지 않는다)
                want = (0.0 if not has_ball[index]
                        else (1.0 if bearing[index] > 0 else -1.0))
                if side[index] != want:
                    self.counters["side_overridden"] += 1
                side[index] = want
            elif self.arm == "B":
                if self._drawn_side[index] == 0.0:
                    self._drawn_side[index] = (1.0 if self._rng.random() < 0.5
                                               else -1.0)
                    self.counters["draws"] += 1
                if side[index] != self._drawn_side[index]:
                    self.counters["side_overridden"] += 1
                side[index] = self._drawn_side[index]
            else:                                   # C
                want = 1.0 if (has_ball[index] and launched[index]) else 0.0
                if float(alarm[index]) != want:
                    self.counters["alarm_overridden"] += 1
                alarm[index] = want
        return alarm, side

    # ------------------------------------------------------------------ #
    def report(self) -> dict[str, Any]:
        return {
            "arm": self.arm, "label": ARM_LABEL[self.arm],
            "expects_readout": self.expects_readout(),
            "seed": self.seed, "n_envs": self.n_envs,
            "counters": dict(self.counters),
            "registered": "D216 ((c)2, 실행 전 커밋)",
            "truth_injected": ARM_TRUTH[self.arm],
            "rule_3": ("정답 주입은 `src/eval/` 안에서만 한다 - 감지기 작업자는 "
                       "프레임만 받고 이 모듈을 보지 않는다 (CLAUDE.md 규칙 3)"),
            "limit": ("이 팔은 **대조군이고 제안이 아니다** - 정답을 쓰므로 "
                      "성능으로 보고하지 않는다"),
        }

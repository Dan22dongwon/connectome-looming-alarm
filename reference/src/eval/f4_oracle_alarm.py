"""D445 - 평가용 상한 신호 (ORACLE): 정답 발사 시각·정답 쪽으로 경보를 만든다. **`src/eval/` 안에서만** 정답을 읽는다 (규칙 3).

이 신호는 감지기가 아니다 `[확실]`. 결과표에서 '평가용 상한'으로 따로 적는다.
경보 = 발사 뒤 첫 프레임(카메라가 공을 처음 볼 수 있는 때, D439)부터 켜짐 · 쪽 = 정답 방위 부호(+1 = 공이 왼쪽).
"""
from __future__ import annotations


def oracle_signal_factory(first_frame_after_launch: int = 1):
    """DodgeVecEnv의 `signal_fn(env, step)` 규약을 따르는 함수를 돌려준다."""

    def signal(env, step):
        torch = env._torch
        n = env.num_envs
        alarm = torch.zeros(n, device=env.device)
        direction = torch.zeros((n, 2), device=env.device)
        for e in range(n):
            if not bool(env.has_ball[e]):
                continue
            if int(env.episode_length_buf[e]) >= int(env.launch_step[e]) + int(first_frame_after_launch):
                alarm[e] = 1.0
                b = float(env.bearing[e])
                direction[e, 1] = 1.0 if b > 0 else (-1.0 if b < 0 else 0.0)
        return alarm, direction

    return signal

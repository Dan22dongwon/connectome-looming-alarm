"""좌우 거울 대칭 규약 (관문 ⓐ 대비 설계안 (a), D168 — **승인 전에는 학습에 쓰지 않는다**).

왜 정당한가 `[확실]`: 과제와 로봇이 좌우 대칭이다 — G1은 좌우 대칭 몸이고, 공의 방위는
U(−30.8°, 30.8°)로 대칭이며, 보상(회피·이동 벌점·밀집 항)에 좌우 비대칭이 없다. 그래서
상태 `s`의 거울 상태 `M(s)`에서 최적 행동은 `−a(s)`다.

무엇을 **하지 않는가** `[확실]`: 거울 전이를 PPO 버퍼에 **넣지 않는다**. D147에서
좌/우 ε-탐색이 무너진 이유가 바로 그것이다 — 저장된 로그확률이 뒤집기 전 표본의
것이어서 off-policy 편향이 생겼다. 거울은 **손실 항**(같은 배치의 추가 전방 계산)과
**모방 단계의 지도학습 증강**으로만 쓴다.

관측 배치 (`scripts/f3_logic.py: observation`):

    [0]      경보                  거울에서 그대로
    [1] [2]  방향 (cos, sin)       sin만 부호 반전
    [3:6]    선속도 (x, y, z)      y 반전 (극성 벡터)
    [6:9]    각속도 (x, y, z)      **x·z 반전, y 유지** (축성 벡터)
    [9:12]   중력 (x, y, z)        y 반전
    [12:15]  직전 행동 (vx, vy, yaw)  vy·yaw 반전
    [15:]    과거 신호 묶음 (경보, cos, sin) × 9   각 묶음의 sin 반전

행동은 이산 3값의 스칼라이므로 **부호 반전**이 거울이다(+1 = 좌 최대, −1 = 우 최대).
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

#: 관측에서 **부호를 반전할** 자리 (0부터)
SIGN_FLIP_BASE = (2, 4, 6, 8, 10, 13, 14)
#: 과거 신호 묶음에서 부호를 반전할 자리 (묶음 안 번호)
SIGN_FLIP_IN_SIGNAL = (2,)


def flip_indices(obs_dim: int, *, base_dim: int = None, signal_dim: int = None
                 ) -> list[int]:
    """그 관측 길이에서 부호를 반전할 자리 전부."""
    from scripts import f3_logic as f3

    base = int(base_dim if base_dim is not None else f3.BASE_OBS_DIM)
    width = int(signal_dim if signal_dim is not None else f3.SIGNAL_DIM)
    out = [i for i in SIGN_FLIP_BASE if i < base]
    index = base
    while index + width <= int(obs_dim):
        out.extend(index + k for k in SIGN_FLIP_IN_SIGNAL if k < width)
        index += width
    return out


def mirror_observation(obs, *, torch=None):
    """관측(또는 관측 묶음)의 거울 상태. 들어온 자료형을 그대로 돌려준다."""
    indices = None
    if torch is not None and hasattr(obs, "shape") and hasattr(obs, "clone"):
        mirrored = obs.clone()
        indices = flip_indices(int(obs.shape[-1]))
        mirrored[..., indices] = -mirrored[..., indices]
        return mirrored
    import numpy as np

    array = np.array(obs, dtype=float, copy=True)
    indices = flip_indices(array.shape[-1])
    array[..., indices] = -array[..., indices]
    if isinstance(obs, tuple):
        return tuple(array.tolist())
    return array


def mirror_action(action, *, torch=None):
    """행동의 거울. 이산 3값 스칼라는 **부호 반전**이다."""
    if torch is not None and hasattr(action, "clone"):
        return -action.clone()
    import numpy as np

    if isinstance(action, (int, float)):
        return -float(action)
    return -np.array(action, dtype=float, copy=True)


def mirror_state(lin_vel, ang_vel, gravity, last_action):
    """몸 상태의 거울 (관측을 만들기 전 단계에서 쓰는 꼴)."""
    lx, ly, lz = (float(v) for v in lin_vel)
    ax, ay, az = (float(v) for v in ang_vel)
    gx, gy, gz = (float(v) for v in gravity)
    vx, vy, yaw = (float(v) for v in last_action)
    return ((lx, -ly, lz), (-ax, ay, -az), (gx, -gy, gz), (vx, -vy, -yaw))


def symmetry_loss(actor, obs, torch, *, weight: float = 1.0):
    """대칭 손실: `π(s) + π(M(s))`가 0이어야 한다 (설계안 (a1)).

    거울 전이를 버퍼에 넣지 않으므로 **off-policy 편향이 없다**(D147의 덫을 피한다).
    같은 배치에 전방 계산 한 번을 더 하는 비용만 든다.
    """
    from tensordict import TensorDict

    flat = obs["policy"] if hasattr(obs, "__getitem__") and not hasattr(obs, "shape") \
        else obs
    mirrored = TensorDict({"policy": mirror_observation(flat, torch=torch)},
                          batch_size=[flat.shape[0]])
    direct = actor(TensorDict({"policy": flat}, batch_size=[flat.shape[0]]),
                   stochastic_output=False)
    reflected = actor(mirrored, stochastic_output=False)
    return float(weight) * torch.mean((direct + reflected) ** 2)


def mirror_batch(X, Y, torch):
    """모방 단계의 거울 증강 (설계안 (a2)): 지도학습이므로 그대로 쓸 수 있다."""
    return (torch.cat([X, mirror_observation(X, torch=torch)], dim=0),
            torch.cat([Y, mirror_action(Y, torch=torch)], dim=0))

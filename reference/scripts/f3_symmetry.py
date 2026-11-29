"""좌우 대칭 손실 — 등록된 꼴은 **연속식** ‖μ(s) + μ(M(s))‖² 하나다 (D182).

경위 `[확실]`: 2026-10-21까지 등록했던 꼴은 유도 범주분포의 **대칭 KL**이었다(D171).
행동이 이산 {정지, 좌, 우}이므로 분포에서 재는 것이 맞다고 봤으나, 그 꼴은 고치려는
증상(한쪽 쏠림)이 심한 구간에서 **기울기를 잃는다**(D181). 상위층 정책은 스칼라
가우시안을 내놓고 환경이 **±1/3로 잘라** 세 행동으로 바꾸므로(`f3_logic.
DISCRETE3_THRESHOLD`) 행동 확률은

    P(좌)  = 1 − Φ((t − μ)/σ),  P(우) = Φ((−t − μ)/σ),  P(정지) = 1 − P(좌) − P(우)

이고, `dP(좌)/dμ = φ((t − μ)/σ)/σ`는 |μ| ≫ t에서 지수적으로 0에 붙는다
(`probability_gradient`가 그 값이다. σ = 0.3이면 |μ| = 2.0에서 3e−7이다). 즉 정책이
한쪽으로 **확신할수록** KL은 되돌릴 힘이 없어진다. 연속식은 μ에 직접 걸려 그 구간에서도
선형 기울기가 남는다.

연속식이 **충분조건**인 근거 `[확실]`(D171에서 이미 적었다): rsl_rl의 스칼라
가우시안은 σ가 **상태에 의존하지 않는다**(`std_param` 하나). 따라서
`μ(M(s)) = −μ(s)`이면 위 세 확률이 **정확히 맞바뀐다**. 임계 밖의 크기 차이까지
같은 무게로 벌하는 **더 강한 조건**이지만, 그 여분은 좌우를 편애하지 않으므로
과제에 해롭지 않다.

실행 쪽 `[확실]`: 상류 rsl_rl `Symmetry.compute_loss`가 이미 이 꼴이다 —
`mse_loss(μ(M(s)), mirror_action(μ(s)).detach())`이고 `mirror_action`이 부호를 뒤집으므로
평균 `(μ(s) + μ(M(s)))²`과 같다. 그래서 **손실을 갈아 끼우지 않는다**: 거울 함수만
`mirror_augmentation`으로 주고 상류 손실을 그대로 쓴다(D182). 거울 전이는
**버퍼에 넣지 않는다**(`use_data_augmentation`은 끈 채로) — 거울 표본을 넣으면 저장된
로그확률이 뒤집기 전 것이어서 off-policy 편향이 생긴다(D147에서 겪었다).

아래 KL 함수들은 **측정용**으로 남긴다 — 손실이 아니라 진단이다(곡선의
`symmetry_discrete_kl` 열). 대칭이 이산 분포에서도 이뤄졌는지 보는 데 쓴다.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

#: 행동 칸 순서 - 이 순서를 바꾸면 `swap_left_right`도 바꿔야 한다
ACTIONS = ("stop", "left", "right")
EPSILON = 1e-8
#: 등록된 손실 꼴 (D182). "kl"은 **측정에만** 쓴다
DEFAULT_FORM = "mse"


def _phi(z):
    """표준정규 누적분포 (numpy 배열·스칼라 모두)."""
    import numpy as np

    return 0.5 * (1.0 + np.vectorize(math.erf)(np.asarray(z, dtype=float)
                                               / math.sqrt(2.0)))


def _threshold(threshold: float | None) -> float:
    from scripts import f3_logic as f3

    return float(f3.DISCRETE3_THRESHOLD if threshold is None else threshold)


def induced_categorical(mean, std, threshold: float | None = None):
    """스칼라 가우시안 → (정지, 좌, 우) 확률. 환경의 자르는 규칙과 **같은 임계값**."""
    import numpy as np

    t = _threshold(threshold)
    mu = np.asarray(mean, dtype=float)
    sigma = np.maximum(np.asarray(std, dtype=float), EPSILON)
    left = 1.0 - _phi((t - mu) / sigma)
    right = _phi((-t - mu) / sigma)
    stop = np.clip(1.0 - left - right, 0.0, 1.0)
    return np.stack([stop, left, right], axis=-1)


def probability_gradient(mean, std, threshold: float | None = None):
    """`dP(좌)/dμ = φ((t − μ)/σ)/σ` — KL 꼴이 기울기를 잃는 조건의 근거 (D181).

    이 값이 0에 붙는 구간(|μ| ≫ t)에서는 **분포에서 재는 어떤 손실도** μ를 되돌릴
    수 없다. 연속식은 이 인자를 거치지 않는다.
    """
    import numpy as np

    t = _threshold(threshold)
    mu = np.asarray(mean, dtype=float)
    sigma = np.maximum(np.asarray(std, dtype=float), EPSILON)
    z = (t - mu) / sigma
    return np.exp(-0.5 * z * z) / (math.sqrt(2.0 * math.pi) * sigma)


def swap_left_right(probabilities):
    """거울: 좌와 우를 맞바꾼다 (정지는 그대로)."""
    import numpy as np

    p = np.asarray(probabilities, dtype=float)
    return np.stack([p[..., 0], p[..., 2], p[..., 1]], axis=-1)


def symmetric_kl(p, q, *, eps: float = EPSILON):
    """대칭 KL (Jeffreys). 두 분포가 같으면 0이고 늘 0 이상이다. **측정용**이다."""
    import numpy as np

    a = np.clip(np.asarray(p, dtype=float), eps, 1.0)
    b = np.clip(np.asarray(q, dtype=float), eps, 1.0)
    a = a / a.sum(axis=-1, keepdims=True)
    b = b / b.sum(axis=-1, keepdims=True)
    return np.sum((a - b) * (np.log(a) - np.log(b)), axis=-1)


def symmetry_penalty(mean_s, mean_mirror, std, *, form: str = DEFAULT_FORM,
                     threshold: float | None = None):
    """상태별 대칭 벌점. `form="mse"`가 **등록된 손실**이고 `"kl"`은 측정용이다(D182)."""
    import numpy as np

    if form == "mse":
        return (np.asarray(mean_s, dtype=float)
                + np.asarray(mean_mirror, dtype=float)) ** 2
    if form != "kl":
        raise ValueError(f"모르는 손실 꼴: {form!r} (mse 또는 kl)")
    direct = induced_categorical(mean_s, std, threshold)
    reflected = swap_left_right(induced_categorical(mean_mirror, std, threshold))
    return symmetric_kl(direct, reflected)


# ------------------------------------------------------------------ #
# rsl_rl의 대칭 확장 자리에 끼우는 쪽 (D171·D182)
# ------------------------------------------------------------------ #
def mirror_augmentation(env=None, obs=None, actions=None):
    """rsl_rl `data_augmentation_func` 규약: `[원본; 거울]`을 이어 붙여 돌려준다.

    **`use_data_augmentation`은 끈 채로** 쓴다 - 거울 표본을 버퍼에 넣으면 저장된
    로그확률이 뒤집기 전 것이어서 off-policy 편향이 생긴다(D147에서 겪었다).
    여기서는 거울 손실(상류 `compute_loss`)만 쓰므로 이 함수는 **손실 계산용**이다.

    상류는 이 함수를 두 번 부른다: 관측으로 한 번(→ `μ(M(s))`를 얻는다), 그리고
    원본 평균으로 한 번(→ `mirror_action(μ(s)) = −μ(s)`). 둘의 MSE가 연속식이다.
    """
    import torch

    from scripts.f3_mirror import mirror_action, mirror_observation

    out_obs = None
    if obs is not None:
        if hasattr(obs, "keys") and not hasattr(obs, "shape"):      # TensorDict
            from tensordict import TensorDict

            flat = obs["policy"]
            mirrored = TensorDict({"policy": mirror_observation(flat, torch=torch)},
                                  batch_size=[int(flat.shape[0])])
            out_obs = torch.cat([obs, mirrored], dim=0)
        else:
            out_obs = torch.cat([obs, mirror_observation(obs, torch=torch)], dim=0)
    out_actions = None
    if actions is not None:
        out_actions = torch.cat([actions, mirror_action(actions, torch=torch)], dim=0)
    return out_obs, out_actions

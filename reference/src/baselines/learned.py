"""기준선 3: 소형 학습형 모델 (연구설계 4장 "소형 학습형 모델").

경로 B와 **같은 VisualFeatures**를 입력으로 쓰는 작은 로지스틱 회귀다.
프레임마다 "지금 접근 중인가"를 0..1로 내고, 임계값을 연속 프레임 수만큼
넘으면 경보한다(다른 기준선과 같은 경보 규칙).

인과성: 프레임 t의 입력은 t, t-2, t-4 프레임의 특징뿐이다. 미래 프레임을
쓰지 않는다(T03과 같은 규약).

라벨은 `src/eval/`이 넘긴다. 이 모듈은 OracleTruth 파일을 열지 않는다.
sklearn을 쓰지 않고 numpy로 직접 학습해 의존성과 시드 재현성을 고정한다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from src.baselines.common import Decision, feature_matrix, trigger_from_signal
from src.encoder.features import EncoderReport

NAME = "learned"
LAGS = (0, 2, 4)
# [추정] 후보 격자 (TUNING_BUDGET = 20)
# [확실] D24: 고른 L2가 격자 최솟값(1e-4)이었다. 예산은 그대로 두고 아래로 넓혔다.
CANDIDATES = [{"l2": l2, "threshold": t}
              for l2 in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2)
              for t in (0.3, 0.5, 0.7, 0.9)]
DEFAULT_FIT = {"epochs": 300, "lr": 0.5}


def featurize(report: EncoderReport) -> np.ndarray:
    """(n_frames, n_features). 과거 지연만 사용한다."""
    f = feature_matrix(report)
    base = np.stack([
        f["angular_size_rad"],
        f["expansion_rate_rad_s"],
        np.abs(f["angular_speed_rad_s"]),
        f["confidence"],
        f["detected"].astype(float),
    ], axis=1)
    columns = []
    for lag in LAGS:
        shifted = np.vstack([np.repeat(base[:1], min(lag, len(base)), axis=0), base[:len(base) - lag]]) \
            if lag else base
        columns.append(shifted)
    return np.hstack(columns)


@dataclass
class LearnedDetector:
    """표준화 + L2 로지스틱 회귀. 시드마다 초기값과 셔플이 달라진다."""

    weights: np.ndarray
    bias: float
    mean: np.ndarray
    std: np.ndarray
    seed: int
    params: dict[str, Any] = field(default_factory=dict)

    def probabilities(self, features: np.ndarray) -> np.ndarray:
        z = (features - self.mean) / self.std
        return 1.0 / (1.0 + np.exp(-(z @ self.weights + self.bias)))

    def decide(self, report: EncoderReport, params: Mapping[str, Any]) -> Decision:
        probs = self.probabilities(featurize(report))
        times = feature_matrix(report)["time_s"]
        threshold = float(params["threshold"])
        trigger = trigger_from_signal(probs, times, threshold, int(params.get("min_frames", 2)))
        return Decision(report.clip_id, trigger, probs, threshold)


def fit(
    features: np.ndarray,
    labels: np.ndarray,
    *,
    seed: int,
    l2: float = 1e-3,
    epochs: int = DEFAULT_FIT["epochs"],
    lr: float = DEFAULT_FIT["lr"],
) -> LearnedDetector:
    """전체 배치 경사하강. 작은 모델이라 결정론적으로 수렴한다."""
    rng = np.random.default_rng(int(seed))
    x = np.asarray(features, dtype=float)
    y = np.asarray(labels, dtype=float)
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std < 1e-9] = 1.0
    z = (x - mean) / std

    w = rng.normal(0.0, 0.01, z.shape[1])
    b = 0.0
    # 클래스 불균형 보정 [추정]: 양성 프레임이 적어 가중치를 둔다
    positive = max(float(y.sum()), 1.0)
    negative = max(float(len(y) - y.sum()), 1.0)
    weight = np.where(y > 0.5, negative / positive, 1.0)
    weight = weight / weight.mean()

    for _ in range(int(epochs)):
        p = 1.0 / (1.0 + np.exp(-(z @ w + b)))
        error = (p - y) * weight
        grad_w = z.T @ error / len(y) + float(l2) * w
        grad_b = float(error.mean())
        w -= lr * grad_w
        b -= lr * grad_b

    return LearnedDetector(weights=w, bias=b, mean=mean, std=std, seed=int(seed),
                           params={"l2": float(l2), "epochs": int(epochs), "lr": float(lr)})

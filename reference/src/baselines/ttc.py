"""기준선 1: 영상 기반 충돌 예상 시간(TTC) (연구설계 4장 "영상 TTC").

고정 실제 크기의 정면 접근 물체에서 TTC ≈ θ / (dθ/dt) 다. 기술문서 3장이
"고정된 실제 크기의 정면 접근 물체에만 영상 크기/변화율 TTC 근사를 사용하며,
횡단·가속·자체 팽창에서는 가정 위반을 표시한다"고 적었으므로, 가정 위반
플래그를 결과에 함께 남긴다.

[추정] 임계값(ttc_s)과 최소 연속 프레임 수는 dev에서 고른다.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from src.baselines.common import Decision, feature_matrix, trigger_from_signal
from src.encoder.features import EncoderReport

NAME = "ttc"
# [추정] 후보 격자 (TUNING_BUDGET = 20)
# [확실] D24 1차 이동: 이전 격자(min_frames 2-3)에서 고른 값이 min_frames=3(최댓값)이라
# 위로 넓혔더니, 이번에는 min_frames=2(최솟값)가 뽑혔다.
# [확실] D24 2차 이동(마지막): 같은 방향(아래)으로 한 번 더 옮긴다. min_frames=1은
# 격자 끝이자 **규칙상 하한**(연속 1프레임 = 지속 조건 없음)이라 더 내려갈 곳이 없다.
CANDIDATES = [{"ttc_s": t, "min_frames": m}
              for t in (0.3, 0.5, 0.9, 1.5, 2.5)
              for m in (1, 2, 3, 4)]


def signal(report: EncoderReport) -> dict[str, np.ndarray]:
    """1/TTC. 팽창하지 않으면 0 (접근 아님)."""
    f = feature_matrix(report)
    size, rate = f["angular_size_rad"], f["expansion_rate_rad_s"]
    inverse_ttc = np.where((rate > 0) & (size > 0), rate / np.maximum(size, 1e-9), 0.0)
    return {"inverse_ttc": inverse_ttc, "times_s": f["time_s"], "confidence": f["confidence"]}


def decide(report: EncoderReport, params: Mapping[str, Any]) -> Decision:
    s = signal(report)
    threshold = 1.0 / float(params["ttc_s"])     # TTC < ttc_s  <=>  1/TTC > 1/ttc_s
    trigger = trigger_from_signal(s["inverse_ttc"], s["times_s"], threshold,
                                  int(params.get("min_frames", 2)))
    return Decision(report.clip_id, trigger, s["inverse_ttc"], threshold)

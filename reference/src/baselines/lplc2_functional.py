"""기준선 2: LPLC2 기능 모사 (연구설계 4장 "LPLC2 기능 모사").

연구설계 2장: "LPLC2의 looming 선택성은 방사형 운동과 관련된 흥분·억제
기전으로 설명되어 왔다". 그 모양만 가져온 공학적 모사다:

    eta(t) = (dθ/dt) * exp(-alpha * θ(t))

팽창 속도는 키우고 이미 큰 각크기는 누른다(억제항). [모름] 원문 반응식의
계수는 확정되지 않았으므로 alpha는 문헌값이 아니라 dev에서 고르는 값이다.
회로 모델이 아니라 **기능 모사**이며, 커넥톰 회로 결과로 부르지 않는다.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from src.baselines.common import Decision, feature_matrix, trigger_from_signal
from src.encoder.features import EncoderReport

NAME = "lplc2_functional"
# [추정] 후보 격자 (TUNING_BUDGET = 20)
# [확실] D24: 고른 임계값이 격자 최솟값(0.2)이었다. 예산은 그대로 두고 아래로 넓혔다.
CANDIDATES = [{"alpha": a, "threshold": t}
              for a in (0.5, 1.5, 3.0, 6.0, 10.0)
              for t in (0.05, 0.1, 0.2, 0.5)]


def signal(report: EncoderReport, alpha: float) -> dict[str, np.ndarray]:
    f = feature_matrix(report)
    expansion = np.maximum(f["expansion_rate_rad_s"], 0.0)
    eta = expansion * np.exp(-float(alpha) * f["angular_size_rad"])
    return {"eta": eta, "times_s": f["time_s"]}


def decide(report: EncoderReport, params: Mapping[str, Any]) -> Decision:
    s = signal(report, float(params["alpha"]))
    threshold = float(params["threshold"])
    trigger = trigger_from_signal(s["eta"], s["times_s"], threshold, int(params.get("min_frames", 2)))
    return Decision(report.clip_id, trigger, s["eta"], threshold)

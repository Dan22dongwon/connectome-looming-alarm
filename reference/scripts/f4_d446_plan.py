"""D446 - TTC ⑦ 보정 관문과 GF 대 TTC 확인 실험 준비 (순수 python, 시험 `tests/test_f4_d446_plan.py`).

D445는 TTC ⑦에 **D321 이전 보정 파일**(`f3_alarm_timing_v5c_pooled_fa010.json`, 임계 0.164823)을 썼다. 그 임계는 오프라인 보정의 Poisson 시드 결함(D321)으로
창 발화 0의 점수(0.164822) 바로 위로 무너진 값이라, 입력 잡음의 발화 1개만으로 경보가 난다 → 폐루프 무공 경보 64/64 (D446 A 재현).
**기존 ⑦ 구현과 D445 설정은 그대로 둔다.** 앞으로의 TTC 팔은 같은 알고리즘에 D321이 고친 보정(임계 0.388309)을 쓰는 **⑦-d321**이다.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TTC_OLD_TIMING = "reports/f3_alarm_timing_v5c_pooled_fa010.json"
TTC_D321_TIMING = "reports/f3_alarm_timing_v5c_pooled_fa010_d321.json"
TTC_ARM = {"detector": "ttc_integrator", "alarm_decoders": None, "timing": TTC_D321_TIMING,
           "readout_report": None, "kind": "worker", "label": "TTC ⑦-d321"}
#: 사전등록 기준 (D446): 독립 검증 장면의 무공 에피소드(6 s) 헛경보율 상한 - GF 공통 예산과 같다
NULL_FA_MAX = 0.10
CONFIRM_SEEDS = (20261201, 20261202)


def ttc_score(count: float, model: dict) -> float:
    return 1 / (1 + math.exp(-(model["weights"][0] * (count - model["mean"][0]) / model["std"][0] + model["bias"])))


def ttc_calibration_problems(timing_path: str, root: Path = ROOT) -> list[str]:
    """TTC 임계가 '창 발화 0 점수'로 무너진 보정을 막는다 (D321 결함 재발 방지)."""
    p = []
    rows = json.loads((root / timing_path).read_text(encoding="utf-8"))["rows"]
    row = next((r for r in rows if r["detector"] == "ttc_integrator" and r["reading"] == "해독기 확률"), None)
    if row is None:
        return [f"{timing_path}에 ttc_integrator 해독기 행이 없다"]
    model = json.loads((root / "reports/f3_alarm_decoders.json").read_text(encoding="utf-8"))["models"]["ttc_integrator"]
    s0, s1 = ttc_score(0, model), ttc_score(1, model)
    thr = float(row["threshold"])
    if thr <= s1 + 1e-9:
        p.append(f"TTC 임계 {thr}가 창 발화 1개 점수 {s1:.6f} 이하다 - 입력 잡음 발화 하나로 경보가 난다 (D321 결함 보정)")
    if abs(thr - s0) < 1e-3:
        p.append(f"TTC 임계 {thr}가 창 발화 0 점수 {s0:.6f}와 같다 - 무공 클립이 전부 발화 0으로 보정된 흔적(시드 결함)")
    return p


def required_pairs(discordance: float, diff: float, za: float = 1.959964, zb: float = 0.841621):
    if diff <= 0 or discordance <= diff * diff:
        return None
    return math.ceil((za * math.sqrt(discordance) + zb * math.sqrt(discordance - diff * diff)) ** 2 / diff ** 2)


def power_at(n: int, discordance: float, diff: float, za: float = 1.959964) -> float | None:
    from statistics import NormalDist
    if diff <= 0 or discordance <= diff * diff:
        return None
    return NormalDist().cdf((diff * math.sqrt(n) - za * math.sqrt(discordance)) / math.sqrt(discordance - diff * diff))

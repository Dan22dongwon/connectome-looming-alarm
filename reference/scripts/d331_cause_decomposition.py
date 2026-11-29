"""D331 보탬: ⑥ 대 ④의 **원인 분해** — `[탐색]` · 기록만, 새 실행 없음.

무엇을 읽는가 `[확실]`
    (A) **폐루프 기록** `f3_expC_records_*.json`(⑥ 원 실행) ·
        `f3_expC_d321_records_main_eng_*.json`(④ D322 고친 재측정) - 8칸.
        여기서 실패 분해 · 남은 시간 분포 · 방향 정답률이 나온다.
    (B) **캡처 수준 보고** `f3_detect_v5c_d{4p4..7p4}.json` - 경보 시 **각크기**와
        **최초 검출 → 경보 프레임 수**, 확인 프레임 설정값(`min_frames`)이 여기에만 있다.

왜 두 출처인가 - 한계를 먼저 적는다 `[확실]`
    폐루프 기록에는 **각크기도, 최초 검출 시각도 없다**(기록 필드가 아니다). 그래서
    3·4번은 **캡처 수준(오프라인)** 값이고 **조준(오프셋/중앙) 구분이 없다**.
    게다가 그 파일의 작동점은 **거리마다 따로 잡은 임계**(`fa_ceiling` 0.2)이고
    2차 폐루프는 **합동 임계 FA ≤ 0.10**(D310)이다 - 같은 작동점이 아니다.
    남은 시간에서 각크기를 **기하로 유도하는 길은 쓰지 않는다**: 유도값이 캡처
    측정값보다 1.43~1.67배 크고 비가 거리마다 달라(이 스크립트가 같이 적는다)
    대용값으로 쓸 수 없다. 못 쟀으면 **못 쟀다고 적는다**(규칙 5).

판정이 아니다 `[확실]`
    전부 `[탐색]`이다. 가설 (가)·(나)의 판정 규칙은 **숫자를 일부 본 뒤에** 적었으므로
    사전 등록이 아니고, 합격·우월성 판단에 쓰지 않는다(D233 (ㄹ)).

    python scripts/d331_cause_decomposition.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.f1_logic import BALL_RADIUS_M  # noqa: E402
from scripts.f3_expC_table import CELLS, FLOOR  # noqa: E402

REPORTS = PROJECT_ROOT / "reports"
GF, ENG = "circuit_gf", "engineered"
#: D308 피격 기준 몸 한계 (선행 시간). 0.58은 격자 끝이라 **상한**이다
BODY_LIMIT_S = {"0p15": 0.58, "0p00": 0.54}
#: 방향 판정에서 빼는 정면 띠 (D301·D315와 같은 자)
FRONTAL_DEG = 5.0
BALL_SPEED_M_S = 10.0
AIM_LABEL = {"0p15": "오프셋 0.15", "0p00": "중앙 조준"}
NEAR = (4.4, 5.4)
FAR = 7.4


def load_rows(name: str):
    path = REPORTS / name
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))["rows"]


def quantiles(values) -> dict:
    """중앙·p25·p75. 값이 없으면 **0으로 메우지 않고** None을 적는다(규칙 5)."""
    if not values:
        return {"n": 0, "median": None, "p25": None, "p75": None}
    import numpy as np

    arr = np.sort(np.asarray(values, dtype=float))
    q = lambda p: round(float(np.percentile(arr, p)), 4)
    return {"n": int(arr.size), "median": q(50), "p25": q(25), "p75": q(75)}


def failure_split(balls, aim: str) -> dict:
    """실패(피격) 분해 - **공 전체 분모**. 한 공은 **한 칸**에만 들어간다.

    순서 `[확실: 정의]`: 경보 없음 → 늦음(남은 시간 < D308 몸 한계) → 방향 틀림
    (정면 띠 밖) → 정면 띠(방향 판정 제외) → 그 밖(제때·방향 맞음인데도 맞음).
    `노출`은 결과와 무관하게 그 칸에 들어간 공의 몫이고, `조건부 피격률`은 그 칸
    안에서 맞은 비율이다 - 분해와 달리 **원인 크기**를 읽을 때 쓴다.
    """
    limit = BODY_LIMIT_S[aim]

    def bucket(row) -> str:
        if not row["alarmed"]:
            return "경보 없음"
        lead = row.get("remaining_s")
        if lead is None:
            return "그 밖"            # 발사 전 경보 - 공에 대한 경보가 아니다
        if float(lead) < limit:
            return "늦음"
        if abs(float(row["bearing_deg"])) < FRONTAL_DEG:
            return "정면 띠"
        return "방향 틀림" if not row["direction_correct"] else "그 밖"

    names = ["경보 없음", "늦음", "방향 틀림", "정면 띠", "그 밖"]
    out = {}
    n = len(balls)
    hits_total = 0
    for name in names:
        here = [r for r in balls if bucket(r) == name]
        hits = [r for r in here if r["hit"]]
        hits_total += len(hits)
        out[name] = {
            "exposure": round(len(here) / n, 4) if n else None,
            "n": len(here),
            "failure_share": round(len(hits) / n, 4) if n else None,
            "hit_rate_given": round(len(hits) / len(here), 4) if here else None,
        }
    hit = sum(1 for r in balls if r["hit"])
    out["검산"] = {
        "n_ball": n, "hit_rate": round(hit / n, 4) if n else None,
        # 합은 **공 수**로 센다 - 몫을 더하면 반올림이 쌓인다 `[확실]`
        "sum_failure_share": round(hits_total / n, 4) if n else None,
        "buckets_cover_every_hit": hits_total == hit,
        "body_limit_s": limit,
        "note": "[확실] 분해의 합 = 피격률 = 1 − 회피율이어야 한다",
    }
    return out


def cell_profile(rows, detector: str, aim: str) -> dict:
    balls = [r for r in rows if r["detector"] == detector and r["has_ball"]]
    alarmed = [r for r in balls if r["alarmed"] and r.get("remaining_s") is not None]
    judged = [r for r in alarmed if abs(float(r["bearing_deg"])) >= FRONTAL_DEG]
    acc = lambda rs: (round(sum(1 for r in rs if r["direction_correct"]) / len(rs), 4)
                      if rs else None)
    n = len(balls)
    k = sum(1 for r in balls if not r["hit"])
    return {
        "n_ball": n, "avoid": round(k / n, 4) if n else None,
        "alarm_rate": round(sum(1 for r in balls if r["alarmed"]) / n, 4) if n else None,
        "failure": failure_split(balls, aim),
        "remaining_s": quantiles([float(r["remaining_s"]) for r in alarmed]),
        "direction": {"accuracy_outside_frontal": acc(judged), "n_judged": len(judged),
                      "accuracy_all_alarmed": acc(alarmed), "n_alarmed": len(alarmed),
                      "note": "[확실] 등록 자는 정면 띠 밖(|방위| ≥ 5°)이다"},
    }


def capture_lateness(distance_tag: str) -> dict | None:
    """캡처 수준의 각크기·검출 지연·확인 프레임. 없으면 None (규칙 5)."""
    path = REPORTS / f"f3_detect_v5c_{distance_tag}.json"
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    out = {"source": path.name, "fa_ceiling": payload.get("fa_ceiling"),
           "operating_point_note": ("[확실] 거리마다 따로 잡은 임계다 - 2차 폐루프의 "
                                    "합동 임계 FA ≤ 0.10(D310)과 같은 작동점이 아니다"),
           "detectors": {}}
    for row in payload["rows"]:
        if row["detector"] not in (GF, ENG):
            continue
        late = row.get("lateness") or {}
        out["detectors"][row["detector"]] = {
            "min_frames": row.get("min_frames"),
            "alarm_rate": row.get("alarm_rate"),
            "angular_size_at_alarm_deg_median": late.get(
                "angular_size_at_alarm_deg_median"),
            "frames_after_first_detection_median": late.get(
                "frames_after_first_detection_median"),
            "confirm_cost_frames_median": late.get("confirm_cost_frames_median"),
            "remaining_s_median": (row.get("remaining_s") or {}).get("median"),
            "direction_accuracy": (row.get("direction_by_bearing") or {}).get("accuracy"),
        }
    return out


def geometric_size_deg(remaining_s: float) -> float:
    """남은 시간에서 **기하로 유도한** 각크기 - 대용값으로 쓰지 않는다 `[추정]`."""
    distance = BALL_SPEED_M_S * float(remaining_s)
    if distance <= 0:
        return float("nan")
    return round(2 * math.degrees(math.atan(BALL_RADIUS_M / distance)), 3)


def derivation_check(capture: dict) -> dict:
    """유도 각크기 대 캡처 측정 각크기 - **비가 거리마다 다르면 못 쓴다**."""
    rows = []
    for tag, got in capture.items():
        if not got:
            continue
        for det, row in got["detectors"].items():
            measured = row["angular_size_at_alarm_deg_median"]
            lead = row["remaining_s_median"]
            if measured is None or lead is None:
                continue
            derived = geometric_size_deg(lead)
            rows.append({"cell": tag, "detector": det, "remaining_s_median": lead,
                         "derived_deg": derived, "measured_deg": measured,
                         "ratio": round(derived / measured, 3)})
    ratios = [r["ratio"] for r in rows]
    return {
        "rows": rows,
        "ratio_span": [min(ratios), max(ratios)] if ratios else None,
        "verdict": ("쓰지 않는다 - 유도값이 측정값보다 크고 비가 거리마다 다르다"
                    if ratios and (max(ratios) - min(ratios)) > 0.05
                    else "비가 거의 일정하다 - 그래도 `[추정]`이다"),
        "note": ("[확실] 유도는 '거리 = 10 m/s × 남은 시간 · 각크기 = 2·atan(R/거리)'이고 "
                 f"R = {BALL_RADIUS_M} m다. 로봇의 이동과 공의 포물선, 인코더가 재는 "
                 "덩어리 크기가 빠져 있다"),
    }


def hypothesis_ga(cells: dict, capture: dict) -> dict:
    """(가) 가까운 칸에서 ④가 지는 것은 **확인 대기로 늦거나 놓쳐서**인가.

    규칙 `[확실: 이 스크립트가 고정]`
        (가-1) 놓침·늦음: 가까운 칸(4.4·5.4 m) **전부**에서 ④의 (경보 없음 + 늦음)
               실패 몫이 ⑥보다 크면 **그렇다**. **바닥 칸(4.4 m · 중앙)은 뺀다** -
               두 감지기의 회피율이 **둘 다 0.0000**이어서 어느 쪽이 나쁜지 물을 수
               없다(D303·D308의 바닥 칸, D331의 칸 평균에서도 뺐다). 뺀 것이
               판정을 바꾸는지 보이기 위해 **넣은 판정도 같이 적는다**.
        (가-2) 기제(좁은 뜻 - 가설이 말한 '확인 대기'): 가까운 거리의 캡처에서 ④의
               **확인 프레임**과 **확정 비용**이 ⑥보다 **크면** 그렇다.
        (가-3) 보탬(넓은 뜻 - 다른 지연 성분): ④의 **최초 검출 → 경보 프레임 수**가
               ⑥보다 크면 그렇다. 판정에는 쓰지 않고 읽기에만 쓴다.
        지지 = (가-1)과 (가-2) 모두 · 반대 = (가-1)이 아니다 ·
        불명 = (가-1)이지만 (가-2)가 아니다.
    """
    near_rows, floor_rows = [], []
    for tag, pair in cells.items():
        if pair["distance_m"] not in NEAR:
            continue
        shares = {}
        for det in (GF, ENG):
            fail = pair[det]["failure"]
            shares[det] = round(fail["경보 없음"]["failure_share"]
                                + fail["늦음"]["failure_share"], 4)
        row = {"cell": tag, "distance_m": pair["distance_m"], "aim": pair["aim"],
               "floor_cell": pair["floor_cell"],
               "miss_late_share_gf": shares[GF],
               "miss_late_share_eng": shares[ENG],
               "eng_worse": shares[ENG] > shares[GF],
               "avoid_gf": pair[GF]["avoid"], "avoid_eng": pair[ENG]["avoid"]}
        (floor_rows if pair["floor_cell"] else near_rows).append(row)
    judged_rows = near_rows
    ga1 = bool(judged_rows) and all(r["eng_worse"] for r in judged_rows)
    with_floor = judged_rows + floor_rows
    ga1_with_floor = bool(with_floor) and all(r["eng_worse"] for r in with_floor)
    mech = []
    for tag, got in capture.items():
        if not got or float(tag[1:4].replace("p", ".")) not in NEAR:
            continue
        gf, eng = got["detectors"].get(GF, {}), got["detectors"].get(ENG, {})
        mech.append({"cell": tag,
                     "min_frames_gf": gf.get("min_frames"),
                     "min_frames_eng": eng.get("min_frames"),
                     "confirm_cost_gf": gf.get("confirm_cost_frames_median"),
                     "confirm_cost_eng": eng.get("confirm_cost_frames_median"),
                     "frames_after_first_gf": gf.get("frames_after_first_detection_median"),
                     "frames_after_first_eng": eng.get("frames_after_first_detection_median"),
                     "alarm_rate_gf": gf.get("alarm_rate"),
                     "alarm_rate_eng": eng.get("alarm_rate")})
    ga2 = bool(mech) and all(
        (m["min_frames_eng"] or 0) > (m["min_frames_gf"] or 0)
        and (m["confirm_cost_eng"] or 0) > (m["confirm_cost_gf"] or 0) for m in mech)
    ga3 = bool(mech) and all(
        (m["frames_after_first_eng"] or 0) > (m["frames_after_first_gf"] or 0)
        for m in mech)
    verdict = "지지" if (ga1 and ga2) else ("반대" if not ga1 else "불명")
    return {"claim": "가까운 칸에서 ④가 지는 것은 확인 대기로 늦거나 놓쳐서다",
            "rule": "(가-1) 놓침·늦음 몫이 ④ > ⑥ (바닥 칸 제외) · "
                    "(가-2) ④의 확인 프레임·확정 비용 > ⑥ · "
                    "(가-3) 보탬: ④의 최초 검출 → 경보 프레임 수 > ⑥ (판정 밖)",
            "near_cells": near_rows, "floor_cells_excluded": floor_rows,
            "mechanism_capture": mech,
            "ga1_miss_or_late_worse_for_eng": ga1,
            "ga1_including_floor_cell": ga1_with_floor,
            "ga2_confirm_wait_bigger_for_eng": ga2,
            "ga3_first_detection_delay_bigger_for_eng": ga3,
            "verdict": verdict, "mark": "[탐색]"}


def hypothesis_na(cells: dict, capture: dict) -> dict:
    """(나) 먼 칸에서 ⑥이 지는 것은 **공이 작을 때 반응이 늦어서**인가.

    규칙 `[확실: 이 스크립트가 고정]`
        (나-1) 7.4 m 캡처에서 ⑥의 **경보 각크기**가 ④보다 **크면** 그렇다
               (크다 = 더 가까워질 때까지 기다렸다).
        (나-2) 7.4 m 폐루프 두 조준 **전부**에서 ⑥의 남은 시간 중앙이 ④보다 **작고**
               늦음 실패 몫이 ④보다 **크면** 그렇다.
        지지 = 둘 다 · 반대 = 둘 다 아니다 · 불명 = 하나만.
    """
    tag = "d7p4"
    got = capture.get(tag)
    size_gf = size_eng = None
    if got:
        size_gf = got["detectors"].get(GF, {}).get("angular_size_at_alarm_deg_median")
        size_eng = got["detectors"].get(ENG, {}).get("angular_size_at_alarm_deg_median")
    na1 = bool(size_gf is not None and size_eng is not None and size_gf > size_eng)
    na1_margin = (round(size_gf - size_eng, 3)
                  if size_gf is not None and size_eng is not None else None)
    far_rows = []
    for cell_tag, pair in cells.items():
        if pair["distance_m"] != FAR:
            continue
        gf_fail, eng_fail = pair[GF]["failure"], pair[ENG]["failure"]
        far_rows.append({
            "cell": cell_tag, "aim": pair["aim"],
            "remaining_median_gf": pair[GF]["remaining_s"]["median"],
            "remaining_median_eng": pair[ENG]["remaining_s"]["median"],
            "late_share_gf": gf_fail["늦음"]["failure_share"],
            "late_share_eng": eng_fail["늦음"]["failure_share"],
            "avoid_gf": pair[GF]["avoid"], "avoid_eng": pair[ENG]["avoid"]})
    na2 = bool(far_rows) and all(
        r["remaining_median_gf"] is not None and r["remaining_median_eng"] is not None
        and r["remaining_median_gf"] < r["remaining_median_eng"]
        and r["late_share_gf"] > r["late_share_eng"] for r in far_rows)
    verdict = "지지" if (na1 and na2) else ("반대" if not (na1 or na2) else "불명")
    return {"claim": "먼 칸에서 ⑥이 지는 것은 공이 작을 때 반응이 늦어서다 "
                     "(경보 각크기가 ④보다 크다)",
            "rule": "(나-1) 7.4 m 캡처 경보 각크기 ⑥ > ④ · "
                    "(나-2) 7.4 m 폐루프에서 ⑥의 남은 시간이 더 작고 늦음 몫이 더 크다",
            "capture_angular_size_deg": {"circuit_gf": size_gf, "engineered": size_eng,
                                         "margin_gf_minus_eng": na1_margin,
                                         "margin_note": ("[확실] 차가 작다 - 중앙값 하나씩의 "
                                                         "비교이고 구간을 내지 않았다"),
                                         "source": got["source"] if got else None},
            "far_cells": far_rows,
            "na1_gf_alarms_at_larger_size": na1,
            "na2_gf_later_in_closed_loop": na2,
            "verdict": verdict, "mark": "[탐색]"}


def build(*, load=load_rows, capture_loader=capture_lateness) -> dict:
    cells, missing = {}, []
    for dist, aim in CELLS:
        tag = f"d{dist}_off{aim}"
        gf_rows = load(f"f3_expC_records_{tag}.json")
        eng_rows = load(f"f3_expC_d321_records_main_eng_{tag}.json")
        if gf_rows is None or eng_rows is None:
            missing.append(f"{tag}: " + " · ".join(
                part for part, rows in (("⑥ 기록 없음", gf_rows), ("④ 기록 없음", eng_rows))
                if rows is None))
            continue
        cells[tag] = {"distance_m": float(dist.replace("p", ".")),
                      "aim": AIM_LABEL[aim], "floor_cell": (dist, aim) in FLOOR,
                      GF: cell_profile(gf_rows, GF, aim),
                      ENG: cell_profile(eng_rows, ENG, aim)}
    capture = {f"d{d}": capture_loader(f"d{d}") for d in ("4p4", "5p4", "6p4", "7p4")}
    capture_missing = [tag for tag, got in capture.items() if got is None]
    return {
        "stage": "d331_cause_decomposition",
        "status": "[탐색] 기록만 - 판정 규칙을 숫자를 본 뒤에 적었으므로 사전 등록이 "
                  "아니고 합격·우월성 판단에 쓰지 않는다 (D233 (ㄹ))",
        "body_limit_s": {AIM_LABEL[k]: v for k, v in BODY_LIMIT_S.items()},
        "body_limit_source": "D308 피격 기준 몸 한계 - 0.58 s는 격자 끝이라 상한이다",
        "cells": cells,
        "capture_level": capture,
        "derivation_check": derivation_check(capture),
        "not_measured": {
            "closed_loop_angular_size_at_alarm": (
                "[확실] 폐루프 기록에 각크기 필드가 없다 - 경보 순간의 각크기는 "
                "캡처 수준 값으로만 적는다. 폐루프에서 재려면 경보 순간의 "
                "`angular_size_rad`를 기록에 더해 8칸을 다시 돌려야 한다(GPU)"),
            "closed_loop_first_detection_to_alarm": (
                "[확실] 폐루프 기록에 최초 검출 시각이 없다 - 검출 → 경보 프레임 수는 "
                "캡처 수준 값으로만 적는다(④ 4~6 · ⑥ 3~4 프레임). 같은 이유로 "
                "폐루프 분포는 **못 쟀다**"),
        },
        "hypotheses": {"가": hypothesis_ga(cells, capture),
                       "나": hypothesis_na(cells, capture)},
        "missing": missing + [f"{tag}: 캡처 보고 없음" for tag in capture_missing],
        "note": ("[확실] 실패 분해는 공 전체 분모이고 한 공은 한 칸에만 들어간다 - "
                 "합이 피격률(1 − 회피율)과 같은지 각 칸의 `검산` 항에서 확인한다. "
                 "없는 칸은 0으로 메우지 않고 `missing`에 적었다(규칙 5)"),
    }


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="D331 보탬 - 원인 분해 [탐색]")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    payload = build()
    out = Path(args.out or (REPORTS / "f3_d331_cause_decomposition.json"))
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n",
                   encoding="utf-8")
    print("[D331 보탬] ⑥ 대 ④ 원인 분해 `[탐색]` - 판정 아님")
    for tag, pair in payload["cells"].items():
        print(f"  {pair['distance_m']} m · {pair['aim']}"
              f"{' (바닥 칸)' if pair['floor_cell'] else ''}")
        for det, label in ((GF, "⑥"), (ENG, "④")):
            got = pair[det]
            fail = got["failure"]
            rem = got["remaining_s"]
            print(f"    {label} 회피 {got['avoid']:.4f} · 경보율 {got['alarm_rate']:.4f} · "
                  f"실패 분해 경보없음 {fail['경보 없음']['failure_share']:.4f} / "
                  f"늦음 {fail['늦음']['failure_share']:.4f} / "
                  f"방향틀림 {fail['방향 틀림']['failure_share']:.4f} / "
                  f"정면띠 {fail['정면 띠']['failure_share']:.4f} / "
                  f"그밖 {fail['그 밖']['failure_share']:.4f} "
                  f"(합 {fail['검산']['sum_failure_share']:.4f} = 피격 "
                  f"{fail['검산']['hit_rate']:.4f})")
            print(f"       남은 시간 중앙 {rem['median']} (p25 {rem['p25']} · "
                  f"p75 {rem['p75']}, n {rem['n']}) · 방향(정면 띠 밖) "
                  f"{got['direction']['accuracy_outside_frontal']}")
    print("  --- 캡처 수준 (각크기 · 검출 지연 · 확인 프레임) ---")
    for tag, got in payload["capture_level"].items():
        if not got:
            print(f"    {tag}: 캡처 보고 없음"); continue
        for det, label in ((GF, "⑥"), (ENG, "④")):
            row = got["detectors"].get(det, {})
            print(f"    {tag} {label} 각크기 {row.get('angular_size_at_alarm_deg_median')}° · "
                  f"검출→경보 {row.get('frames_after_first_detection_median')} 프레임 · "
                  f"확인 프레임 {row.get('min_frames')} · 확정 비용 "
                  f"{row.get('confirm_cost_frames_median')} · 캡처 경보율 "
                  f"{row.get('alarm_rate')}")
    chk = payload["derivation_check"]
    print(f"  유도 각크기 검사: 비 {chk['ratio_span']} → {chk['verdict']}")
    for key, got in payload["hypotheses"].items():
        print(f"  가설 ({key}) **{got['verdict']}** - {got['claim']}")
    for line in payload["missing"]:
        print("  빠짐:", line)
    print(f"[적었다] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

r"""E-1·E-2 사전등록과 결과 분석 (D425). 순수 함수다 - 시뮬레이터를 띄우지 않는다.

    python scripts/f4_stand_e1_report.py --register          # 자료를 보기 **전에**
    python scripts/f4_stand_e1_report.py --write             # 자료를 본 **뒤**

판정 규칙은 **등록 커밋에 함께 들어간다** `[확실]`: 숫자를 보고 규칙을 고르면
아무것도 가르지 못한다(D408에서 겪었다).
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts import f4_stand_e1 as e1               # noqa: E402
from scripts import f4_stand_metrics as sm          # noqa: E402

REPORTS = PROJECT_ROOT / "reports"
PREREG_OUT = REPORTS / "f4" / "f4_stand_e1_registration.json"
REPORT_OUT = REPORTS / "f4" / "f4_stand_e1_report.json"
#: `[확실]` 새 파일 이름이다 - D424의 결과 파일을 **덮어쓰지 않는다**.
#: 2차(`e1b`)가 **유효한** 실행이다 - 1차는 60 s 관찰이 에피소드(38 s)를 넘어
#: 37.5 s에서 시간 초과 리셋을 품었다(D425 §6). 1차도 버리지 않고 증거로 읽는다.
E1_PATH = REPORTS / "f4_stand_e1b_R0clip_val20261119.json"
E1_RUN1_PATH = REPORTS / "f4_stand_e1_R0clip_val20261119.json"
D424_PATH = REPORTS / "f4_stand_audit_R0clip_val20261119.json"

#: `[확실]` D424가 같은 체크포인트·같은 시드로 낸 값. 견주는 자리다.
D424_REFERENCE = {
    "window": "3~33 s (안정화 3 s + 창 30 s)",
    "foot_travel_median_m": 0.019288,
    "contact_slip_median_m": 0.01656,
    "slip_rate_median_mm_s": 0.552,
    "both_contact_envs": 511,
    "n_envs": 512,
    "time_constant_s": 144.6,
    "inter_foot_angle_median_deg": 179.848,
    "rolling_share": 0.0047,
    "sign_unknown": ("[모름] D424는 벌어짐/모임의 **부호**를 가리지 못했다 - "
                     "변위만 적고 발의 위치를 적지 않았다. E-2가 이것을 메운다"),
}


# --------------------------------------------------------------------------- #
# 자료 읽기
# --------------------------------------------------------------------------- #

def load(path: Path = E1_PATH) -> dict:
    if not path.is_file():
        raise SystemExit(f"측정 파일이 없다: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _windows(payload: Mapping[str, Any]) -> dict[str, dict]:
    block = payload.get("stand_e1") or {}
    rows = block.get("windows") or []
    if not rows:
        raise SystemExit("`stand_e1.windows`가 비었다 - --stand_e1로 돌렸는가")
    return {str(w["id"]): w for w in rows}


def _per_env_worst(window: Mapping[str, Any], key: str) -> list[float]:
    """두 발 가운데 **나쁜 쪽**으로 환경당 한 값."""
    return [max(float(v) for v in row) for row in window["per_foot"][key]]


def _per_env_sum(window: Mapping[str, Any], key: str) -> list[float]:
    return [sum(float(v) for v in row) for row in window["per_foot"][key]]


def _lift_free_share(window: Mapping[str, Any]) -> float:
    counts = window["per_foot"]["lift_count"]
    free = sum(1 for row in counts if sum(int(v) for v in row) == 0)
    return free / max(1, len(counts))


# --------------------------------------------------------------------------- #
# 창 하나의 요약
# --------------------------------------------------------------------------- #

def window_summary(window: Mapping[str, Any]) -> dict:
    """지시서 1절이 요구한 여섯 가지를 그 창의 **자기 기준점**으로 적는다."""
    length_s = float(window["length_s"])
    travel = _per_env_worst(window, "origin_max_disp_m")
    slip_path = _per_env_worst(window, "contact_slip_path_m")
    origin_path = _per_env_worst(window, "origin_path_m")
    roll_path = _per_env_worst(window, "rolling_path_m")
    both = [float(v) for v in window["both_contact_share"]]
    base = window["base"]
    n = len(travel)
    splits = [e1.roll_slip_split(o, s, r)
              for o, s, r in zip(origin_path, slip_path, roll_path)]
    return {
        "id": window["id"], "t0_s": window["t0_s"], "t1_s": window["t1_s"],
        "length_s": length_s,
        "n_envs": n,
        "n_steps_measured": window["n_steps_measured"],
        "allowed_drift_rate_mm_s": round(
            sm.allowed_drift_rate_mm_s(length_s), 6),
        # ① 발 시작점 대비 최대 변위 (= 기존 `foot_travel_m`과 같은 정의)
        "foot_origin_max_disp_m": e1._stats(travel),
        "foot_origin_drift_rate_mm_s": e1._stats(
            [v / length_s * 1000.0 for v in travel]),
        # ② 양발 접촉률
        "both_contact_share": e1._stats(both),
        "both_contact_full_envs": sum(1 for v in both if v >= 1.0),
        # ③ 개별 발 들림
        "lift_free_share": round(_lift_free_share(window), 6),
        "lift_total": sum(int(v) for row in window["per_foot"]["lift_count"]
                          for v in row),
        "lift_longest_ms": e1._stats(_per_env_worst(window, "lift_longest_ms")),
        "lifted_envs": [i for i, row in
                        enumerate(window["per_foot"]["lift_count"])
                        if sum(int(v) for v in row) > 0],
        # ④ 실제 접촉점 미끄러짐 (구름을 뺀 것)
        "contact_slip_path_m": e1._stats(slip_path),
        "contact_slip_rate_mm_s": e1._stats(
            [v / length_s * 1000.0 for v in slip_path]),
        "foot_origin_path_m": e1._stats(origin_path),
        "rolling_path_m": e1._stats(roll_path),
        "slip_share": e1._stats([s["slip_share"] for s in splits]),
        "roll_share": e1._stats([s["roll_share"] for s in splits]),
        "closure_failures": sum(1 for s in splits if s["closure_ok"] is False),
        # ⑤·⑥ 몸통
        "base_speed_mean_m_s": e1._stats([float(v) for v in
                                          base["speed_mean_m_s"]]),
        "base_ang_vel_rms_rad_s": e1._stats([float(v) for v in
                                             base["ang_vel_rms_rad_s"]]),
        "base_net_disp_m": e1._stats([float(v) for v in
                                      (base["net_disp_m"] or [])]),
        "tilt_mean_deg": e1._stats([float(v) for v in base["tilt_mean_deg"]]),
        "tilt_start_deg": e1._stats([float(v) for v in
                                     (base["tilt_start_deg"] or [])]),
        "tilt_end_deg": e1._stats([float(v) for v in
                                   (base["tilt_end_deg"] or [])]),
        # E-2 발쌍 기하 - **부호**
        "pair_geometry": pair_geometry(window),
    }


def pair_geometry(window: Mapping[str, Any]) -> dict:
    """E-2: 발별 세계 좌표 xy에서 벌어짐·모임·공통 표류를 가른다."""
    start = window["per_foot"].get("xy_start_m")
    end = window["per_foot"].get("xy_end_m")
    if not start or not end:
        return {"verdict": "[모름] - 발 xy가 기록되지 않았다"}
    rows = [{"left_start": s[0], "left_end": e[0],
             "right_start": s[1], "right_end": e[1]}
            for s, e in zip(start, end)]
    return e1.pair_geometry_summary(rows)


# --------------------------------------------------------------------------- #
# 구간 시계열 - 감쇠와 정상 상태
# --------------------------------------------------------------------------- #

def bin_series(payload: Mapping[str, Any]) -> dict:
    """구간(기본 1 s)별 **환경 중앙값** 수열. 감쇠를 여기서 본다."""
    block = (payload.get("stand_e1") or {}).get("bins")
    if not block:
        return {"verdict": "[모름] - 구간 시계열이 없다"}
    bin_s = float(block["bin_s"])
    steps = [int(v) for v in block["steps_per_bin"]]
    values = block["values"]

    def median_rate(key: str, scale: float) -> list[float]:
        rows = values[key]
        out = []
        for b, n_steps in enumerate(steps):
            if n_steps <= 0:
                out.append(None)
                continue
            col = [float(row[b]) for row in rows]
            out.append(st.median(col) * scale / bin_s)
        return out

    slip = median_rate("slip_path_m", 1000.0)           # mm/s
    origin = median_rate("origin_path_m", 1000.0)
    speed = [None if s <= 0 else st.median([float(r[b]) for r in
                                            values["base_speed_m_s"]]) / s
             for b, s in enumerate(steps)]
    tilt = [None if s <= 0 else st.median([float(r[b]) for r in
                                           values["tilt_deg"]]) / s
            for b, s in enumerate(steps)]
    contact = [None if s <= 0 else st.median([float(r[b]) for r in
                                              values["both_contact"]]) / s
               for b, s in enumerate(steps)]
    width = [None if s <= 0 else st.median([float(r[b]) for r in
                                            values["stance_width_m"]]) / s
             for b, s in enumerate(steps)]
    clean = [v for v in slip if v is not None]
    fit = (e1.decay_fit(clean, bin_s=bin_s) if len(clean) >= 6
           else {"verdict": "[모름] - 구간이 모자란다"})
    # 초기 과도를 뺀 뒤의 적합 - 첫 3 s는 자세 회복이라 다른 기전이다
    late = [v for v in slip[int(round(3.0 / bin_s)):] if v is not None]
    fit_late = (e1.decay_fit(late, bin_s=bin_s) if len(late) >= 6
                else {"verdict": "[모름] - 구간이 모자란다"})
    return {
        "bin_s": bin_s, "n_bins": len(steps),
        "slip_rate_mm_s": [None if v is None else round(v, 6) for v in slip],
        "origin_rate_mm_s": [None if v is None else round(v, 6)
                             for v in origin],
        "base_speed_mm_s": [None if v is None else round(v * 1000.0, 6)
                            for v in speed],
        "tilt_deg": [None if v is None else round(v, 6) for v in tilt],
        "both_contact_share": [None if v is None else round(v, 6)
                               for v in contact],
        "stance_width_m": [None if v is None else round(v, 6) for v in width],
        "decay_all": fit,
        "decay_after_3s": fit_late,
        "note": ("[확실] 구간값은 환경 **중앙값**이다 - 꼬리가 두꺼운 양의 평균은 "
                 "판정에 쓰지 않는다(되풀이하지 말 것: 평균 금지)"),
    }


# --------------------------------------------------------------------------- #
# A · B · C 판정과 보고 묶기
# --------------------------------------------------------------------------- #

def pooled_block(windows: Mapping[str, Mapping[str, Any]],
                 ids: Sequence[str]) -> dict:
    """여러 창을 합쳐 **환경당 나쁜 쪽**으로 한 묶음을 만든다 (A는 W1+W2)."""
    travel_rows, slip_rows, speed_rows, head_rows, lift_free = [], [], [], [], 1.0
    n = None
    for wid in ids:
        w = windows[wid]
        travel_rows.append(_per_env_worst(w, "origin_max_disp_m"))
        slip_rows.append(_per_env_worst(w, "contact_slip_path_m"))
        speed_rows.append([float(v) for v in w["base"]["speed_mean_m_s"]])
        head_rows.append([float(v) for v in w["base"]["ang_vel_rms_rad_s"]])
        n = len(travel_rows[-1]) if n is None else n
    lift_counts = []
    for env in range(n or 0):
        total = 0
        for wid in ids:
            total += sum(int(v) for v in
                         windows[wid]["per_foot"]["lift_count"][env])
        lift_counts.append(total)
    lift_free = (sum(1 for c in lift_counts if c == 0) / max(1, len(lift_counts)))
    worst_travel = [max(col) for col in zip(*travel_rows)]
    worst_slip = [max(col) for col in zip(*slip_rows)]
    med_speed = [max(col) for col in zip(*speed_rows)]
    med_head = [max(col) for col in zip(*head_rows)]
    travel_stats = e1._stats(worst_travel)
    return {
        "windows": list(ids),
        "slip_median_m": travel_stats["median"],
        "slip_p95_m": travel_stats["p95"],
        "contact_slip_median_m": e1._stats(worst_slip)["median"],
        "lift_free_share": round(lift_free, 6),
        "both_contact_envs": min(
            sum(1 for v in windows[wid]["both_contact_share"]
                if float(v) >= 1.0) for wid in ids),
        "n_envs": n,
        "base_speed_mean_median": e1._stats(med_speed)["median"],
        "head_rate_rms_median": e1._stats(med_head)["median"],
        "metric_note": ("[확실] 판정에 쓰는 변위는 **발 원점의 창 시작점 대비 "
                        "최대 변위**다 - D423·D424가 쓴 `foot_travel_m`과 같은 "
                        "정의여서 견줄 수 있다. 접촉점 미끄러짐은 따로 적는다"),
    }


def episode_check(payload: Mapping[str, Any], bins: Mapping[str, Any]) -> dict:
    """에피소드가 관찰을 덮었는가, 창 안에 **리셋**이 있는가.

    1차 실행이 여기서 걸렸다 `[확실]`: 평가기의 에피소드 길이가 `stand30`
    일정(38 s)에 맞춰 박혀 있어 60 s 관찰의 37.5 s에서 리셋이 일어났고,
    W3의 수치는 **걸은 것이 아니라** 기준점이 옮겨간 것이었다.
    """
    setup = payload.get("setup") or {}
    total_s = float((payload.get("stand_e1") or {}).get("total_s") or 0.0)
    effective = setup.get("episode_length_s_effective")
    speeds = bins.get("base_speed_mm_s") or []
    hits = e1.reset_bins(speeds)
    bin_s = float(bins.get("bin_s") or 1.0)
    problems: list[str] = []
    if effective is not None:
        problems.extend(e1.episode_problems(total_s, float(effective)))
    else:
        problems.append("[모름] `episode_length_s_effective`가 없다 - 1차 실행의 "
                        "파일에는 덮어쓰기 **전** 값만 남아 있다")
    if hits:
        problems.append(
            f"창 안에서 몸통 속도가 뛴 구간이 있다 {hits} - **시간 초과 리셋**의 "
            f"흔적이므로 그 뒤의 창은 기준점이 옮겨간 값이다")
    return {
        "total_s": total_s,
        "episode_length_s_effective": effective,
        "episode_length_s_recorded": setup.get("episode_length_s"),
        "covers_observation": (None if effective is None
                               else not e1.episode_problems(total_s,
                                                            float(effective))),
        "reset_bins": hits,
        "usable_until_s": (round(hits[0] * bin_s, 3) if hits else total_s),
        "problems": problems,
        "rule": ("[확실] 관찰 + 여유 5 s를 에피소드가 덮어야 한다 - "
                 "`f4_stand_e1.episode_problems`가 실행 전에 막는다"),
    }


def discarded_run_block(run1: Mapping[str, Any]) -> dict:
    """1차 실행(리셋을 품은 판)을 **증거로** 읽는다. 판정에는 쓰지 않는다."""
    bins = bin_series(run1)
    check = episode_check(run1, bins)
    windows = _windows(run1)
    summaries = {wid: window_summary(w) for wid, w in windows.items()}
    hits = check["reset_bins"]
    before = after = None
    speeds = bins.get("base_speed_mm_s") or []
    if hits:
        index = hits[0]
        before = speeds[index - 1] if index else None
        after = speeds[index]
    return {
        "path": str(E1_RUN1_PATH.relative_to(PROJECT_ROOT)),
        "reset_bins": hits,
        "reset_at_s": check["usable_until_s"],
        "base_speed_before_mm_s": before,
        "base_speed_after_mm_s": after,
        "first_bin_speed_mm_s": (speeds[0] if speeds else None),
        "episode_length_s_effective": check["episode_length_s_effective"],
        "w2_foot_disp_median_m": summaries["W2"]["foot_origin_max_disp_m"][
            "median"],
        "w3_foot_disp_median_m": summaries["W3"]["foot_origin_max_disp_m"][
            "median"],
        "w3_both_contact_full_envs": summaries["W3"]["both_contact_full_envs"],
        "w3_lift_free_share": summaries["W3"]["lift_free_share"],
        "why": ("[확실] 1차 실행의 W3은 **판정에 쓰지 않는다** - 리셋 뒤의 값이 "
                "창 시작점을 기준으로 재어져 발 변위가 커 보인다. W2는 리셋 "
                "전이므로 유효하고 2차와 견주는 자리가 된다"),
        "reset_signature": ("[확실] 리셋 구간의 값이 **창의 첫 구간과 같다** - "
                            "같은 초기 과도응답이 다시 시작된 것이다"),
    }


def build(payload: Mapping[str, Any] | None = None,
          run1_payload: Mapping[str, Any] | None = None) -> dict:
    data = payload or load()
    windows = _windows(data)
    summaries = {wid: window_summary(w) for wid, w in windows.items()}
    bins = bin_series(data)

    a_block = pooled_block(windows, ("W1", "W2"))
    b_block = pooled_block(windows, ("W3",))
    verdict = e1.abc_verdict(a_block, b_block, dodge_measured=False)

    w2, w3 = summaries.get("W2"), summaries.get("W3")
    rates = None
    if w2 and w3:
        centre_gap = ((w3["t0_s"] + w3["t1_s"]) - (w2["t0_s"] + w2["t1_s"])) / 2.0
        rates = e1.window_rate_comparison(
            w2_rate_mm_s=w2["contact_slip_rate_mm_s"]["median"],
            w3_rate_mm_s=w3["contact_slip_rate_mm_s"]["median"],
            gap_s=centre_gap)
        rates["d424_time_constant_s"] = D424_REFERENCE["time_constant_s"]
        tau = rates["implied_time_constant_s"]
        rates["consistent_with_d424"] = (
            None if tau is None else bool(0.5 <= tau / 144.6 <= 2.0))
        rates["why"] = (
            "[추정] D424는 env 0의 5 s 구간 평균에서 145 s를 얻었다. 두 창의 "
            "중앙값 비가 주는 시간상수와 **같은 자리**(0.5~2배)면 그 추정이 "
            "버틴다. 벗어나면 D424의 외삽이 틀린 것이다")

    steady = None
    fit = bins.get("decay_after_3s") or {}
    if fit.get("steady_state_estimate") is not None:
        floor = float(fit["steady_state_estimate"])
        target = e1.window_drift_rates()["W3"]
        usable = floor > 0.0
        steady = {
            "steady_state_slip_rate_mm_s": round(floor, 6),
            "target_rate_mm_s": target,
            # **음수 바닥값을 통과로 읽지 않는다** `[확실]`: 창이 시간상수보다
            # 훨씬 짧으면 세 점 외삽이 음수로 떨어진다. 그것은 "0보다 작은
            # 미끄러짐"이 아니라 **외삽이 안 된다**는 뜻이다 (규칙 5·6).
            "meets_target": (bool(floor <= target) if usable else None),
            "usable": usable,
            "fit": fit,
            "verdict": (
                f"**정상 상태 {floor:.4g} mm/s** `[추정]` - 목표 {target} mm/s를 "
                + ("채운다" if floor <= target else "못 채운다") if usable else
                "[모름] - 세 점 외삽이 **음수**로 떨어졌다. 창(60 s)이 시간상수"
                "(≈144 s)보다 훨씬 짧아 바닥값을 가릴 수 없다는 뜻이고, "
                "'미끄러짐이 0보다 작다'는 뜻이 아니다"),
            "why": ("[추정] 등간격 세 점의 지수 바닥값이다. 창이 시간상수보다 "
                    "짧으면 외삽이므로 `[추정]`을 떼지 않는다"),
        }

    claim = verdict["overall"]["summary"]
    episode = episode_check(data, bins)

    # 학습 없는 개선(D-①: 안정화를 늘린다)이 어디까지 가는가 - **외삽이다**
    tau = ((bins.get("decay_after_3s") or {}).get("time_constant_s"))
    projection = None
    if w3 is not None:
        projection = e1.settle_to_target_s(
            measured_m=w3["foot_origin_max_disp_m"]["median"],
            target_m=e1.THRESHOLDS["slip_median_m"], tau_s=tau)
        projection["measured_window"] = "W3 (30~60 s)"
        projection["total_settle_s"] = (
            None if projection["extra_s"] is None
            else round(float(w3["t0_s"]) + projection["extra_s"], 3))
        projection["caveat"] = (
            "[추정] 창 전체의 변위가 순간 비율과 같은 비로 줄어든다는 가정이 "
            "든다. 그리고 이것은 **A(초기부터)를 고치지 않는다** - 기다리는 "
            "동안의 초기 구간은 그대로다")

    # 리셋이 있어도 그 **앞의 연속 구간**은 유효한 자료다 - 버리지 않는다.
    bin_s = float(bins.get("bin_s") or 1.0)
    start = int(round(3.0 / bin_s))
    cut = (episode["reset_bins"][0] if episode["reset_bins"]
           else len(bins.get("slip_rate_mm_s") or []))
    clean_vals = [v for v in (bins.get("slip_rate_mm_s") or [])[start:cut]
                  if v is not None]
    clean = {
        "from_s": round(start * bin_s, 3),
        "to_s": round(cut * bin_s, 3),
        "n_bins": len(clean_vals),
        "fit": (e1.decay_fit(clean_vals, bin_s=bin_s) if len(clean_vals) >= 6
                else {"verdict": "[모름] - 구간이 모자란다"}),
        "why": ("[확실] 첫 3 s(자세 회복)를 빼고, **리셋 앞**까지의 연속 구간만 "
                "쓴다. 리셋 뒤는 기준점이 옮겨가므로 같은 수열이 아니다"),
    }
    return {
        "stage": "f4_stand_e1",
        "registered": "D425 (초기 STAND 과도응답 진단 - E-1·E-2)",
        "baseline_policy": "r0clip (D421 · 가중치·설정 불변)",
        "checkpoint": e1.CHECKPOINT,
        "checkpoint_sha256": e1.CHECKPOINT_SHA256,
        "setup": {k: v for k, v in (data.get("setup") or {}).items()
                  if k in ("label", "num_envs", "seed", "hand_clip",
                           "physics_step_s", "sample_step_s", "checkpoint",
                           "usd_path", "e1", "obs_dim", "action_dim")},
        "runtime_s": data.get("runtime_s"),
        "windows": summaries,
        "window_note": e1.WINDOW_NOTE,
        "episode": episode,
        "run1_discarded": (None if run1_payload is None
                           else discarded_run_block(run1_payload)),
        "bins": bins,
        "clean_decay": clean,
        "learning_free_projection": projection,
        "abc": verdict,
        "a_block": a_block, "b_block": b_block,
        "window_rate_comparison": rates,
        "steady_state": steady,
        "d424_reference": dict(D424_REFERENCE),
        "claim_guard": {
            "claim": claim,
            "problems": e1.claim_problems(verdict, claim),
            "rule": verdict["overall"]["forbidden_claim"],
        },
        "thresholds": dict(e1.THRESHOLDS),
        "training_runs": 0,
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", action="store_true",
                        help="사전등록을 쓴다 (실행 **전에**)")
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--path", default=str(E1_PATH))
    parser.add_argument("--no_run1", action="store_true",
                        help="1차 실행(폐기한 판)을 읽지 않는다")
    args = parser.parse_args(argv)

    if args.register:
        bad = e1.prereg_problems()
        if bad:
            print("등록에 흠이 있다:", bad)
            return 1
        if PREREG_OUT.is_file():
            print(f"이미 등록되어 있다: {PREREG_OUT} - 덮어쓰지 않는다")
            return 1
        PREREG_OUT.parent.mkdir(parents=True, exist_ok=True)
        PREREG_OUT.write_text(
            json.dumps(e1.PREREG, indent=1, ensure_ascii=False) + "\n",
            encoding="utf-8")
        print(f"[f4] 사전등록 -> {PREREG_OUT}")
        print(f"  정책 {e1.PREREG['policy']} · 자르기 {e1.PREREG['hand_clip']} · "
              f"{e1.PREREG['num_envs']}환경 · 시드 {e1.PREREG['seed']} · "
              f"본 평가 {e1.PREREG['runs']}회 · 학습 {e1.PREREG['training']}건")
        for w in e1.PREREG["windows"]:
            print(f"  {w['id']} {w['t0_s']}~{w['t1_s']} s - {w['what']}")
        print(f"  허용 표류율 {e1.PREREG['window_drift_rates_mm_s']} mm/s")
        return 0

    run1 = (json.loads(E1_RUN1_PATH.read_text(encoding="utf-8"))
            if E1_RUN1_PATH.is_file() and not args.no_run1 else None)
    payload = build(load(Path(args.path)), run1_payload=run1)
    ep = payload["episode"]
    print(f"[f4] 조건: 에피소드 {ep['episode_length_s_effective']} s (기록된 값 "
          f"{ep['episode_length_s_recorded']}) · 관찰 {ep['total_s']} s · 창 안 "
          f"리셋 {ep['reset_bins'] or '없음'} · 관찰을 덮는다 "
          f"{ep['covers_observation']}")
    for problem in ep["problems"]:
        print(f"  흠: {problem}")
    if payload["run1_discarded"]:
        r1 = payload["run1_discarded"]
        print(f"[f4] 1차 실행(폐기): {r1['reset_at_s']} s에서 리셋 - 몸통 속도 "
              f"{r1['base_speed_before_mm_s']} → {r1['base_speed_after_mm_s']} mm/s "
              f"(첫 구간 {r1['first_bin_speed_mm_s']}) · W2 "
              f"{r1['w2_foot_disp_median_m']} m은 유효 · W3 "
              f"{r1['w3_foot_disp_median_m']} m은 리셋 탓")
    print(f"[f4] E-1 결과 - {payload['setup'].get('label')} · "
          f"{payload['setup'].get('num_envs')}환경 · 시드 "
          f"{payload['setup'].get('seed')} · 실행 {payload['runtime_s']} s")
    print(f"\n{'창':4} {'길이':>6} {'발 변위 중앙':>13} {'표류율':>9} "
          f"{'미끄러짐':>10} {'양발접촉':>9} {'들림없음':>9}")
    for wid in ("W1", "W2", "W3"):
        w = payload["windows"].get(wid)
        if not w:
            continue
        print(f"{wid:4} {w['length_s']:6.1f} "
              f"{w['foot_origin_max_disp_m']['median']:13.6f} "
              f"{w['foot_origin_drift_rate_mm_s']['median']:9.4f} "
              f"{w['contact_slip_path_m']['median']:10.6f} "
              f"{w['both_contact_full_envs']:4d}/{w['n_envs']:<4d} "
              f"{w['lift_free_share']:9.4f}")
    for wid in ("W1", "W2", "W3"):
        w = payload["windows"].get(wid)
        if not w:
            continue
        g = w["pair_geometry"]
        print(f"\n{wid} 발쌍: 벌어짐 {g.get('spread_envs')} · 모임 "
              f"{g.get('converge_envs')} · 공통 표류 {g.get('common_drift_envs')} · "
              f"[모름] {g.get('unknown_envs')} / {g.get('n')}")
        if g.get("width_change_m"):
            print(f"   보폭 변화 중앙값 {g['width_change_m']['median']} m · "
                  f"p5 {g['width_change_m']['p5']} · p95 {g['width_change_m']['p95']}")
        print(f"   미끄러짐 몫 {w['slip_share']['median']} · 구름 몫 "
              f"{w['roll_share']['median']} · 기울기 "
              f"{w['tilt_start_deg']['median']}° → {w['tilt_end_deg']['median']}°")
    rates = payload["window_rate_comparison"]
    if rates:
        print(f"\nW2 → W3 미끄러짐 {rates['w2_rate_mm_s']} → "
              f"{rates['w3_rate_mm_s']} mm/s (비 {rates['ratio']}) · "
              f"함의 시간상수 {rates['implied_time_constant_s']} s · "
              f"D424의 {rates['d424_time_constant_s']} s와 같은 자리 "
              f"{rates['consistent_with_d424']}")
    fit = payload["bins"].get("decay_after_3s") or {}
    print(f"\n3 s 뒤 감쇠 적합: {fit.get('verdict')}")
    if fit.get("time_constant_s"):
        print(f"  시간상수 {fit['time_constant_s']} s · r² {fit.get('r_squared')} · "
              f"바닥값 {fit.get('steady_state_estimate')} mm/s")
    if payload["steady_state"]:
        s = payload["steady_state"]
        print(f"  정상 상태 {s['steady_state_slip_rate_mm_s']} mm/s 대 목표 "
              f"{s['target_rate_mm_s']} mm/s → 채움 {s['meets_target']}")
        print(f"  {s['verdict']}")
    proj = payload["learning_free_projection"]
    if proj:
        print(f"\n학습 없는 외삽: W3 {proj['ratio']:.4f}배 → {proj['verdict']}")
        print(f"  곧 안정화 {proj['total_settle_s']} s면 문턱을 채운다 `[추정]` - "
              f"{proj['caveat']}")
    abc = payload["abc"]
    print(f"\n판정 A({abc['A']['window']}) {abc['A']['passed']} · "
          f"B({abc['B']['window']}) {abc['B']['passed']} · C {abc['C']['verdict']}")
    for key in ("A", "B"):
        for rule in abc[key]["failed_rules"]:
            print(f"  {key} 미달: {rule}")
    print(f"  {abc['overall']['summary']}")
    print(f"  {abc['overall']['forbidden_claim']}")
    if payload["claim_guard"]["problems"]:
        print("  문구 관문:", payload["claim_guard"]["problems"])
    if args.write:
        REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
        REPORT_OUT.write_text(
            json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
            encoding="utf-8")
        print(f"\n[f4] -> {REPORT_OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

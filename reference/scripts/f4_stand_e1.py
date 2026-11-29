r"""E-1·E-2 — 초기 STAND 과도응답 진단의 **순수 계산부** (D425). 토치 없이 돈다.

D424가 남긴 물음은 하나다 `[확실]`: R0clip의 발 미끄러짐은 **끝나지 않은 과도응답**
(시간상수 ≈145 s)으로 보이는데, 창이 30 s뿐이라 **정상 상태 값을 모른다**. 그래서
지시서(2026-11-20)는 같은 초기 조건에서 **60 s**를 돌려 세 구간을 나란히 보라고 했다.

    W1  0~3 s    초기 자세 안정화 과정        ← D424에서는 **재지 않았다**
    W2  3~33 s   기존 정지 측정 기준          ← D424와 **같은 창**이어야 비교가 된다
    W3  30~60 s  긴 안정화 이후의 정지 상태   ← 새로 보는 것

W2와 W3는 30~33 s를 **일부러 겹친다** - 지시서가 그 경계를 그렇게 적었고, 겹침을
없애려고 창을 옮기면 W2가 기존 기준과 달라져 D424와 견줄 수 없게 된다.

이 파일이 지키는 것 셋 `[확실]`:

1. **창마다 기준점이 다르다.** 변위는 그 창이 **시작되는 순간**의 발 위치에서 센다.
   같은 0.015 m 문턱도 3 s 창에서는 5 mm/s, 30 s 창에서는 0.5 mm/s다 (되풀이 ⑭).
2. **A·B·C를 가른다.** A(초기부터 서 있는 능력) · B(안정화 뒤 유지) · C(회피 즉시성).
   이번 실험은 C를 **재지 않으므로** C는 언제나 `[모름]`이고, "회피는 그대로일
   것"이라고 **가정하지 않는다**.
3. **30 s 기다려 통과한 것을 '초기부터 완전 정지'로 적지 못한다.** `claim_problems`가
   문구를 검사해 막는다.
"""

from __future__ import annotations

import math
import statistics as st
from collections.abc import Mapping, Sequence
from typing import Any, Callable

from scripts import f4_stand_metrics as sm

# --------------------------------------------------------------------------- #
# 조건 - 바꾸지 않는 것들
# --------------------------------------------------------------------------- #

CHECKPOINT = "runs/f4_pilot3_R0_seed20271101/rsl_rl/model_5998.pt"
CHECKPOINT_SHA256 = "f7d9a189304af84465f1d500d32eba0cffe17ec98c8e0e11ef22813fd6adc9b9"

TOTAL_S = 60.0
#: `[확실]` D424가 돈 창. W2는 **이것과 같아야** 두 회차를 견줄 수 있다.
REGISTERED_STAND_WINDOW = (3.0, 33.0)

WINDOWS: tuple[dict[str, Any], ...] = (
    {"id": "W1", "t0_s": 0.0, "t1_s": 3.0,
     "what": "초기 자세 안정화 과정",
     "why": ("[확실] D424는 이 구간을 **재지 않았다** - `collect_from`이 안정화 "
             "뒤였다. 초기부터 서 있는 능력(A)은 이 창에서만 보인다")},
    {"id": "W2", "t0_s": 3.0, "t1_s": 33.0,
     "what": "기존 정지 측정 기준 (D424와 같은 창)",
     "why": ("[확실] 안정화 3 s + 창 30 s는 등록된 측정 조건이다. 같은 창이어야 "
             "D424의 수치(중앙값 0.019288 m)와 견줄 수 있다")},
    {"id": "W3", "t0_s": 30.0, "t1_s": 60.0,
     "what": "긴 안정화 이후의 정지 상태",
     "why": ("[확실] 과도응답이 시간상수 ≈145 s로 가라앉는다면 이 창의 값은 W2보다 "
             "작아야 한다. 정상 상태 값을 재는 창이다")},
)

WINDOW_NOTE = (
    "[확실] W2와 W3는 30~33 s를 **일부러 겹친다** - 지시서가 그 경계를 그렇게 "
    "적었다. 겹침을 없애려고 창을 옮기면 W2가 기존 기준(3~33 s)과 달라져 D424와 "
    "견줄 수 없게 된다. 겹치는 3 s는 두 창 모두에 들어가므로 두 값은 **독립 표본이 "
    "아니다** - 차를 적을 때 이 사실을 함께 적는다")

#: `[확실]` D423이 등록한 문턱을 **그대로** 쓴다. 결과를 보고 낮추지 않는다.
THRESHOLDS: dict[str, float] = {
    "slip_median_m": 0.015,
    "slip_p95_m": 0.030,
    "lift_free_share_min": 1.0,
    "base_speed_m_s": 0.03,
    "head_rate_rad_s": 0.148,
}


# --------------------------------------------------------------------------- #
# 창 분할
# --------------------------------------------------------------------------- #

def window_problems(windows: Sequence[Mapping[str, Any]] = WINDOWS,
                    total_s: float = TOTAL_S) -> list[str]:
    """창 정의의 흠. 돌리기 **전에** 검사한다."""
    problems: list[str] = []
    ids = [w["id"] for w in windows]
    if ids != ["W1", "W2", "W3"]:
        problems.append(f"창이 W1·W2·W3가 아니다: {ids}")
    for w in windows:
        t0, t1 = float(w["t0_s"]), float(w["t1_s"])
        if t1 <= t0:
            problems.append(f"{w['id']}: 창이 비었거나 뒤집혔다 ({t0}~{t1})")
        if t0 < 0.0 or t1 > float(total_s):
            problems.append(f"{w['id']}: 창이 실행 길이 {total_s} s를 벗어난다 "
                            f"({t0}~{t1})")
    for w in windows:
        if w["id"] != "W2":
            continue
        span = (float(w["t0_s"]), float(w["t1_s"]))
        if span != REGISTERED_STAND_WINDOW:
            problems.append(
                f"W2가 등록된 정지 창 {REGISTERED_STAND_WINDOW[0]}~"
                f"{REGISTERED_STAND_WINDOW[1]} s와 다르다 {span} - D424와 견줄 수 "
                "없게 된다")
    return problems


def window_steps(windows: Sequence[Mapping[str, Any]], dt_s: float,
                 total_s: float) -> list[dict]:
    """각 창의 물리 스텝 경계. 창이 실행 길이를 넘으면 **거부한다**."""
    if dt_s <= 0:
        raise ValueError("물리 스텝은 양수여야 한다")
    rows = []
    for w in windows:
        t0, t1 = float(w["t0_s"]), float(w["t1_s"])
        if t1 > float(total_s) + 1e-12:
            raise ValueError(f"{w['id']}의 창 끝 {t1} s가 실행 길이 "
                             f"{total_s} s를 넘는다")
        step0 = int(round(t0 / dt_s))
        step1 = int(round(t1 / dt_s))
        rows.append({"id": w["id"], "t0_s": t0, "t1_s": t1,
                     "step0": step0, "step1": step1,
                     "n_steps": step1 - step0,
                     "length_s": round(t1 - t0, 6)})
    return rows


def window_drift_rates(windows: Sequence[Mapping[str, Any]] = WINDOWS,
                       threshold_m: float = THRESHOLDS["slip_median_m"]
                       ) -> dict[str, float]:
    """창마다 같은 문턱이 허용하는 **표류율**(mm/s). 되풀이하지 말 것 ⑭."""
    return {w["id"]: round(sm.allowed_drift_rate_mm_s(
        float(w["t1_s"]) - float(w["t0_s"]), threshold_m), 6) for w in windows}


# --------------------------------------------------------------------------- #
# 에피소드 길이 - 관찰보다 길어야 한다 (D425 §6에서 배웠다)
# --------------------------------------------------------------------------- #

#: `[확실]` 1차 실행이 37.5 s에서 **시간 초과 리셋**을 지났다. 평가기의
#: `longest = SETTLE_S + STAND_S + 5.0` = 38.0 s가 `stand30` 일정에 맞춰 박혀
#: 있었고 새 60 s 관찰을 **셈에 넣지 않았다**. 그래서 W3(30~60 s)이 리셋을
#: 품어 발 변위 중앙값 0.69 m·양발 접촉 0/512가 되었다 - 걸은 것이 아니라
#: 기준점이 리셋으로 옮겨간 것이다.
EPISODE_MARGIN_S = 5.0


def required_episode_length_s(total_s: float,
                              margin_s: float = EPISODE_MARGIN_S) -> float:
    """관찰 길이에 여유를 더한 에피소드 길이."""
    if total_s <= 0:
        raise ValueError("관찰 길이는 양수여야 한다")
    return float(total_s) + float(margin_s)


def reset_bins(series: Sequence[float | None], factor: float = 5.0,
               floor: float = 1.0) -> list[int]:
    """조용한 수열에서 **갑자기 뛴** 구간. 시간 초과 리셋의 흔적이다.

    첫 구간은 비교할 앞이 없으므로 세지 않는다 - 창의 시작은 언제나 전이다.
    `None`은 건너뛰고 분모에서 빼지 않는다(규칙 5: 0으로 바꾸지 않는다).
    """
    out: list[int] = []
    previous = None
    for index, value in enumerate(series):
        if value is None:
            continue
        if (previous is not None and float(value) > float(floor)
                and float(value) > factor * float(previous)):
            out.append(index)
        previous = float(value)
    return out


def episode_problems(total_s: float, episode_length_s: float,
                     margin_s: float = EPISODE_MARGIN_S) -> list[str]:
    """에피소드가 관찰을 **덮는가**. 모자라면 돌리기 전에 멈춘다."""
    need = required_episode_length_s(total_s, margin_s)
    if float(episode_length_s) < need:
        return [f"에피소드 길이 {float(episode_length_s)} s가 관찰 "
                f"{float(total_s)} s + 여유 {float(margin_s)} s = {need} s보다 "
                "짧다 - 창 안에서 **시간 초과 리셋**이 일어난다"]
    return []


# --------------------------------------------------------------------------- #
# E-2 발쌍 기하 - 벌어짐 · 모임 · 공통 표류를 **부호로** 가른다
# --------------------------------------------------------------------------- #

_MOTION_EPS_M = 1e-9


def foot_pair_geometry(left_start: Sequence[float], left_end: Sequence[float],
                       right_start: Sequence[float], right_end: Sequence[float]
                       ) -> dict:
    """두 발의 **세계 좌표 xy**에서 보폭 변화의 부호와 공통 표류를 가른다.

    D424는 순 미끄러짐 **벡터의 사잇각**만 적어 179.85°(서로 반대)까지는 알았으나
    **벌어지는지 모이는지**를 `[모름]`으로 남겼다. 위치를 적으면 한 줄로 갈린다.
    """
    ls, le = [float(v) for v in left_start], [float(v) for v in left_end]
    rs, re = [float(v) for v in right_start], [float(v) for v in right_end]
    width_start = math.dist(ls, rs)
    width_end = math.dist(le, re)
    dl = [le[0] - ls[0], le[1] - ls[1]]
    dr = [re[0] - rs[0], re[1] - rs[1]]
    common = math.hypot((dl[0] + dr[0]) / 2.0, (dl[1] + dr[1]) / 2.0)
    differential = math.hypot(dl[0] - dr[0], dl[1] - dr[1])
    moved = max(math.hypot(*dl), math.hypot(*dr))
    change = width_end - width_start
    if moved < _MOTION_EPS_M:
        verdict = "[모름] - 두 발이 움직이지 않았다"
    elif differential > common:
        verdict = ("**벌어진다** - 두 발이 서로 반대로 가고 보폭이 커진다"
                   if change > 0 else
                   "**모인다** - 두 발이 서로 반대로 가고 보폭이 작아진다"
                   if change < 0 else
                   "[불확실] - 서로 반대로 가는데 보폭이 그대로다")
    elif common > differential:
        verdict = "**공통 표류** - 두 발이 같은 방향으로 간다"
    else:
        verdict = "[불확실] - 공통 성분과 차 성분이 같다"
    # 발마다 **바깥쪽 성분**을 적는다 - 방향을 크기와 따로 본다.
    # 바깥쪽 축은 창 시작 때 상대 발에서 자기 발로 향하는 방향이다.
    out_l = out_r = None
    if width_start > 1e-9:
        axis = [(ls[0] - rs[0]) / width_start, (ls[1] - rs[1]) / width_start]
        out_l = dl[0] * axis[0] + dl[1] * axis[1]
        out_r = -(dr[0] * axis[0] + dr[1] * axis[1])
    return {
        "stance_width_start_m": round(width_start, 9),
        "stance_width_end_m": round(width_end, 9),
        "width_change_m": round(change, 9),
        "left_disp_m": round(math.hypot(*dl), 9),
        "right_disp_m": round(math.hypot(*dr), 9),
        "outward_left_m": (None if out_l is None else round(out_l, 9)),
        "outward_right_m": (None if out_r is None else round(out_r, 9)),
        "outward_both": (None if out_l is None
                         else bool(out_l > 0 and out_r > 0)),
        "common_mode_m": round(common, 9),
        "differential_m": round(differential, 9),
        "verdict": verdict,
    }


def _stats(values: Sequence[float]) -> dict:
    vals = sorted(float(v) for v in values if v is not None)
    missing = sum(1 for v in values if v is None)
    if not vals:
        return {"median": None, "p5": None, "p95": None, "min": None,
                "max": None, "n": len(values), "n_missing": missing}
    return {"median": round(st.median(vals), 9),
            "p5": round(vals[int(0.05 * len(vals))], 9),
            "p95": round(vals[min(len(vals) - 1, int(0.95 * len(vals)))], 9),
            "min": round(vals[0], 9), "max": round(vals[-1], 9),
            "n": len(values), "n_missing": missing}


def pair_geometry_summary(rows: Sequence[Mapping[str, Any]]) -> dict:
    """환경별 발쌍 기하를 센 표. **분모를 지킨다** (규칙 5)."""
    per_env = [foot_pair_geometry(r["left_start"], r["left_end"],
                                  r["right_start"], r["right_end"])
               for r in rows]
    spread = sum(1 for r in per_env if r["verdict"].startswith("**벌어"))
    converge = sum(1 for r in per_env if r["verdict"].startswith("**모인"))
    drift = sum(1 for r in per_env if r["verdict"].startswith("**공통"))
    unknown = len(per_env) - spread - converge - drift
    return {
        "n": len(per_env),
        "spread_envs": spread,
        "converge_envs": converge,
        "common_drift_envs": drift,
        "unknown_envs": unknown,
        "both_outward_envs": sum(1 for r in per_env
                                 if r["outward_both"] is True),
        "outward_unknown_envs": sum(1 for r in per_env
                                    if r["outward_both"] is None),
        "width_change_m": _stats([r["width_change_m"] for r in per_env]),
        "left_disp_m": _stats([r["left_disp_m"] for r in per_env]),
        "right_disp_m": _stats([r["right_disp_m"] for r in per_env]),
        "outward_left_m": _stats([r["outward_left_m"] for r in per_env]),
        "outward_right_m": _stats([r["outward_right_m"] for r in per_env]),
        "stance_width_start_m": _stats([r["stance_width_start_m"]
                                        for r in per_env]),
        "common_mode_m": _stats([r["common_mode_m"] for r in per_env]),
        "differential_m": _stats([r["differential_m"] for r in per_env]),
        "note": ("[확실] `unknown_envs`에는 '움직이지 않았다'와 '공통과 차가 같다'가 "
                 "함께 들어간다 - 0으로 바꾸지 않고 분모에 남긴다"),
    }


# --------------------------------------------------------------------------- #
# 구름과 미끄러짐 (지시서 5절 4)
# --------------------------------------------------------------------------- #

def roll_slip_split(origin_path_m: float, slip_path_m: float,
                    roll_path_m: float) -> dict:
    """원점 경로를 **접촉점 미끄러짐**과 **발 구름**으로 나눈 몫.

    두 성분은 벡터이므로 크기의 합이 원점 경로와 꼭 같지는 않다 - 그 어긋남을
    `closure_error_share`로 **적어 둔다** (숨기면 근사가 깨진 자리를 못 본다).
    """
    if origin_path_m is None or float(origin_path_m) <= 0.0:
        return {"slip_share": None, "roll_share": None,
                "closure_error_share": None, "closure_ok": None,
                "verdict": "[모름] - 원점이 움직이지 않았다"}
    origin = float(origin_path_m)
    slip, roll = float(slip_path_m), float(roll_path_m)
    slip_share = slip / origin
    roll_share = roll / origin
    closure = abs(slip + roll - origin) / origin
    if slip_share < 0.1:
        verdict = "거의 전부 **구름**이다 - 접촉점은 제자리다"
    elif slip_share < 0.5:
        verdict = "**구름이 우세**하지만 미끄러짐도 있다"
    elif slip_share < 0.9:
        verdict = "**미끄러짐이 우세**하다"
    else:
        verdict = "거의 전부 **미끄러짐**이다 - 발이 통째로 밀린다"
    return {"slip_share": round(slip_share, 6),
            "roll_share": round(roll_share, 6),
            "closure_error_share": round(closure, 6),
            "closure_ok": bool(closure <= 0.2),
            "verdict": verdict}


# --------------------------------------------------------------------------- #
# 감쇠 적합 - 시간상수와 **정상 상태**
# --------------------------------------------------------------------------- #

def steady_state_three_point(v1: float, v2: float, v3: float) -> float | None:
    """등간격 세 점에서 지수의 **바닥값**. 평평하면 `None`이다 (규칙 5).

    v(t) = v∞ + A·e^(−t/τ)를 등간격 t = 0, h, 2h에 넣으면
    v∞ = (v1·v3 − v2²) / (v1 + v3 − 2·v2)다 `[추정]` - 지수꼴이라는 가정이 든다.
    """
    a, b, c = float(v1), float(v2), float(v3)
    denom = a + c - 2.0 * b
    if abs(denom) < 1e-15:
        return None
    return (a * c - b * b) / denom


def decay_fit(bin_values: Sequence[float], bin_s: float,
              min_bins: int = 6) -> dict:
    """구간 평균 수열이 **가라앉는가**, 그렇다면 바닥은 얼마인가.

    `time_constant_s`는 로그-선형 최소제곱으로 센다 `[추정]`. 바닥값이 뚜렷하면
    **바닥을 뺀 뒤** 적합한다 - 빼지 않으면 시간상수가 길게 치우친다.
    """
    rows = [float(v) for v in bin_values]
    if len(rows) < min_bins:
        raise ValueError(f"구간이 {min_bins}개보다 적다: {len(rows)}")
    if bin_s <= 0:
        raise ValueError("구간 길이는 양수여야 한다")
    times = [(k + 0.5) * float(bin_s) for k in range(len(rows))]
    non_increasing = all(b <= a + 1e-15 for a, b in zip(rows, rows[1:]))
    decaying = rows[-1] < rows[0]
    monotone = bool(non_increasing and decaying)

    i0, i2 = 0, len(rows) - 1
    if (i2 - i0) % 2:
        i2 -= 1
    i1 = (i0 + i2) // 2
    floor = steady_state_three_point(rows[i0], rows[i1], rows[i2])
    first = rows[0]
    floor_meaningful = (floor is not None and floor > 0.05 * first
                        and floor < first)

    tau = r2 = None
    if decaying:
        base = floor if floor_meaningful else 0.0
        pts = [(t, v - base) for t, v in zip(times, rows) if v - base > 0]
        if len(pts) >= 3:
            xs = [p[0] for p in pts]
            ys = [math.log(p[1]) for p in pts]
            n = len(xs)
            mx, my = sum(xs) / n, sum(ys) / n
            sxx = sum((x - mx) ** 2 for x in xs)
            sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
            if sxx > 0:
                slope = sxy / sxx
                if slope < 0:
                    tau = round(-1.0 / slope, 4)
                    pred = [my + slope * (x - mx) for x in xs]
                    ss_res = sum((y - p) ** 2 for y, p in zip(ys, pred))
                    ss_tot = sum((y - my) ** 2 for y in ys)
                    r2 = round(1.0 - ss_res / ss_tot, 6) if ss_tot > 0 else None

    window_s = len(rows) * float(bin_s)
    if not decaying and rows[-1] > rows[0]:
        verdict = ("**증가**한다 - 감쇠가 아니다. 과도응답으로 적지 않는다")
    elif not decaying:
        verdict = ("**정상 상태**다 - 구간 평균이 가라앉지 않는다. 남은 양은 "
                   "과도응답의 꼬리가 아니라 정상 상태 값이다")
    elif floor_meaningful:
        verdict = (f"**바닥값이 0이 아닌 과도응답** - 시간상수 {tau} s로 가라앉지만 "
                   f"**정상 상태**가 {floor:.6g}로 남는다 `[추정]`")
    elif tau is not None and tau > window_s:
        verdict = (f"**끝나지 않은 과도응답** - 단조 감쇠하고 시간상수 {tau} s가 창 "
                   f"{window_s} s보다 길다 `[추정]`")
    else:
        verdict = (f"**과도응답이고 창 안에서 거의 끝난다** (시간상수 {tau} s) "
                   "`[추정]`")
    return {
        "n_bins": len(rows), "bin_s": float(bin_s), "window_s": window_s,
        "first": round(first, 9), "last": round(rows[-1], 9),
        "monotone_decay": monotone,
        "non_increasing": bool(non_increasing),
        "time_constant_s": tau,
        "r_squared": r2,
        "steady_state_estimate": (None if floor is None else round(floor, 9)),
        "steady_state_nonzero": bool(floor_meaningful),
        "floor_subtracted": bool(floor_meaningful),
        "verdict": verdict,
    }


def window_rate_comparison(w2_rate_mm_s: float, w3_rate_mm_s: float,
                           gap_s: float) -> dict:
    """두 창의 평균 표류율이 **함의하는** 시간상수. 나빠졌으면 `None`이다."""
    a, b = float(w2_rate_mm_s), float(w3_rate_mm_s)
    if a <= 0 or b <= 0:
        raise ValueError("표류율은 양수여야 한다")
    improved = b < a
    tau = (round(float(gap_s) / math.log(a / b), 6) if improved else None)
    return {
        "w2_rate_mm_s": round(a, 6), "w3_rate_mm_s": round(b, 6),
        "gap_s": float(gap_s),
        "ratio": round(b / a, 6),
        "improved": bool(improved),
        "implied_time_constant_s": tau,
        "note": ("[추정] 두 창의 **중심 시각** 차를 쓴 1차 어림이다. 두 창은 "
                 "30~33 s를 겹치므로 독립 표본이 아니고, 감쇠가 지수꼴이라는 "
                 "가정이 든다"),
    }


# --------------------------------------------------------------------------- #
# 학습 없는 개선의 외삽 - 얼마나 더 기다리면 문턱을 채우는가
# --------------------------------------------------------------------------- #

def settle_to_target_s(measured_m: float, target_m: float,
                       tau_s: float | None) -> dict:
    """지수 감쇠를 가정하면 **얼마나 더 안정화**해야 문턱을 채우는가 `[추정]`.

    창 전체의 양이 순간 비율과 같은 비로 줄어든다는 가정이 든다 - 창이
    시간상수보다 짧을 때의 어림이고, 측정이 아니다.
    """
    measured, target = float(measured_m), float(target_m)
    if measured <= 0 or target <= 0:
        raise ValueError("두 값은 양수여야 한다")
    ratio = measured / target
    if ratio <= 1.0:
        return {"ratio": round(ratio, 6), "already_met": True, "extra_s": 0.0,
                "verdict": "이미 문턱을 채운다 - 더 기다릴 것이 없다"}
    if tau_s is None or float(tau_s) <= 0:
        return {"ratio": round(ratio, 6), "already_met": False,
                "extra_s": None,
                "verdict": ("[모름] - 시간상수가 없어 얼마나 더 기다려야 하는지 "
                            "셀 수 없다")}
    extra = float(tau_s) * math.log(ratio)
    return {
        "ratio": round(ratio, 6), "already_met": False,
        "extra_s": round(extra, 9),
        "tau_s": float(tau_s),
        "verdict": (f"`[추정]` 같은 시간상수로 가라앉으면 **{extra:.1f} s 더** "
                    f"안정화해야 문턱을 채운다 (비 {ratio:.4f})"),
    }


# --------------------------------------------------------------------------- #
# A · B · C를 가른다 (지시서 3절)
# --------------------------------------------------------------------------- #

def _block_rules(block: Mapping[str, Any]) -> list[str]:
    failed: list[str] = []
    med = block.get("slip_median_m")
    p95 = block.get("slip_p95_m")
    if med is None or float(med) > THRESHOLDS["slip_median_m"]:
        failed.append(f"접촉 중 발 변위 중앙값 {med} > "
                      f"{THRESHOLDS['slip_median_m']} m")
    if p95 is None or float(p95) > THRESHOLDS["slip_p95_m"]:
        failed.append(f"발 변위 p95 {p95} > {THRESHOLDS['slip_p95_m']} m")
    share = block.get("lift_free_share")
    if share is None or float(share) < THRESHOLDS["lift_free_share_min"]:
        failed.append(f"발 들림이 없는 환경 비율 {share} < "
                      f"{THRESHOLDS['lift_free_share_min']} (들림이 있었다)")
    speed = block.get("base_speed_mean_median")
    if speed is not None and float(speed) > THRESHOLDS["base_speed_m_s"]:
        failed.append(f"몸통 속도 중앙값 {speed} > {THRESHOLDS['base_speed_m_s']} m/s")
    head = block.get("head_rate_rms_median")
    if head is not None and float(head) > THRESHOLDS["head_rate_rad_s"]:
        failed.append(f"머리 각속도 RMS 중앙값 {head} > "
                      f"{THRESHOLDS['head_rate_rad_s']} rad/s")
    return failed


def abc_verdict(a_block: Mapping[str, Any], b_block: Mapping[str, Any],
                dodge_measured: bool = False) -> dict:
    """**서로 다른 연구 목표 셋**을 따로 판정한다.

    A 초기부터 안정적으로 서 있는 능력  (W1+W2 - 과도응답을 **포함하는** 창)
    B 안정화 시간이 지난 뒤 정지를 유지하는 능력 (W3)
    C 회피 명령에 빠르게 출발하는 능력 (**이번에 재지 않는다**)
    """
    a_failed = _block_rules(a_block)
    b_failed = _block_rules(b_block)
    a_pass, b_pass = not a_failed, not b_failed
    out = {
        "A": {"what": "초기부터 안정적으로 서 있는 능력",
              "window": "W1+W2", "passed": a_pass, "failed_rules": a_failed,
              "measured": dict(a_block),
              "why": ("[확실] 과도응답을 **포함하는** 창으로 판정한다 - 초기부터 "
                      "서 있는지는 초기를 포함해야 보인다")},
        "B": {"what": "안정화 시간이 지난 뒤 정지를 유지하는 능력",
              "window": "W3", "passed": b_pass, "failed_rules": b_failed,
              "measured": dict(b_block),
              "why": ("[확실] 30 s 안정화 뒤의 창이다. A와 **다른 능력**이고, 이 "
                      "통과가 A의 통과를 뜻하지 않는다")},
        "C": {"what": "회피 명령을 받으면 빠르게 출발할 수 있는 능력",
              "window": None,
              "passed": (None if not dodge_measured else None),
              "failed_rules": [],
              "verdict": ("[모름] - 이번 E-1에서 회피를 **측정하지 않았다**"),
              "why": ("[확실] 기존 회피 성능이 유지된다고 **가정하지 않는다** - "
                      "지시서 3절이 그렇게 적었다. 판정하려면 회피 단계를 "
                      "따로 돌려야 한다")},
    }
    out["overall"] = {
        "initial_standstill_achieved": a_pass,
        "post_settle_standstill_achieved": b_pass,
        "dodge_unverified": not dodge_measured,
        "forbidden_claim": (
            "[확실] **30 s 기다려** B를 통과한 것을 '초기부터 완전 정지에 성공'으로 "
            "적지 않는다 - A와 B는 서로 다른 연구 목표다"),
        "summary": (
            "A 통과 · B 통과" if a_pass and b_pass else
            "A 미달 · B 통과 - **안정화 뒤**의 정지만 기준을 채운다"
            if b_pass else
            "A 통과 · B 미달 - 초기는 되는데 뒤가 나빠진다"
            if a_pass else
            "A 미달 · B 미달"),
    }
    return out


_A_CLAIMS = ("초기부터 완전 정지", "초기부터 정지", "처음부터 완전",
             "초기 정지에 성공", "초기부터 완전히", "처음부터 발이 완전")
_C_CLAIMS = ("유지", "그대로", "비퇴화", "바뀌지 않", "같다")


def claim_problems(verdict: Mapping[str, Any], claim: str) -> list[str]:
    """보고 문구가 **증거를 넘는지** 검사한다. 넘으면 고쳐 쓴다."""
    problems: list[str] = []
    overall = verdict["overall"]
    text = str(claim)
    if not overall["initial_standstill_achieved"]:
        for key in _A_CLAIMS:
            if key in text:
                problems.append(
                    f"A가 미달인데 '{key}'라고 적고 있다 - "
                    + overall["forbidden_claim"])
                break
    if overall["dodge_unverified"] and "회피" in text:
        for key in _C_CLAIMS:
            if key in text:
                problems.append(
                    f"회피를 재지 않았는데 '{key}'라고 적고 있다 - C는 `[모름]`이다")
                break
    return problems


# --------------------------------------------------------------------------- #
# GPU 비용 사전 확인 (지시서 4절)
# --------------------------------------------------------------------------- #

def gpu_cost_model(points: Sequence[Mapping[str, float]]) -> dict:
    """측정된 (시뮬레이션 길이, 실행 시간) 점들에서 **시작 비용과 초당 비용**.

    `predict_s`는 함수다 - JSON에 쓸 때는 `predicted_s`의 숫자를 쓴다.
    """
    rows = [(float(p["sim_s"]), float(p["runtime_s"])) for p in points]
    if len(rows) < 2:
        raise ValueError("점이 두 개보다 적다")
    rows.sort()
    (s0, r0), (s1, r1) = rows[0], rows[-1]
    if s1 - s0 <= 0:
        raise ValueError("시뮬레이션 길이가 서로 다른 점이 있어야 한다")
    rate = (r1 - r0) / (s1 - s0)
    startup = r0 - s0 * rate

    def predict(sim_s: float) -> float:
        return startup + float(sim_s) * rate

    return {
        "points": [{"sim_s": s, "runtime_s": r} for s, r in rows],
        "startup_s": round(startup, 6),
        "rate_s_per_sim_s": round(rate, 6),
        "predict_s": predict,
        "predicted_s": {str(k): round(predict(k), 1)
                        for k in (6.0, 33.0, 39.0, 60.0)},
        "note": ("[추정] 두 점을 잇는 1차 모형이다. 환경 수·계측 깃발이 같은 점끼리 "
                 "써야 뜻이 있다"),
    }


# --------------------------------------------------------------------------- #
# 사전등록
# --------------------------------------------------------------------------- #

PREREG: dict[str, Any] = {
    "registered": "D425 (초기 STAND 과도응답 진단 - E-1·E-2)",
    "approved": "사용자 승인 2026-11-20 (E-1·E-2만 · PPO 재학습 불승인)",
    "policy": "r0clip (D421 기준 정책 · **가중치와 설정을 바꾸지 않는다**)",
    "checkpoint": CHECKPOINT,
    "checkpoint_sha256": CHECKPOINT_SHA256,
    "hand_clip": "on",
    "command": [0.0, 0.0, 0.0],
    "total_s": TOTAL_S,
    "windows": [dict(w) for w in WINDOWS],
    "window_note": WINDOW_NOTE,
    "window_drift_rates_mm_s": window_drift_rates(),
    "num_envs": 512,
    "num_envs_why": ("[확실] 되풀이하지 말 것 ⑤ - 폭주 비율의 정확 95 % 상한을 "
                     "판정하려면 256환경에서는 통과 가능한 개수가 0이 된다. 정지 "
                     "평가는 512환경을 쓴다"),
    "seed": 20261119,
    "final_seed_forbidden": 20271119,
    "runs": 1,
    "wiring_check": 1,
    "training": 0,
    "instruments": ["E-1(3구간 계측)", "E-2(발별 세계 좌표 xy)"],
    "measures_per_window": [
        "발 시작점 대비 최대 변위", "양발 접촉률", "개별 발 들림(횟수·지속)",
        "실제 접촉점 미끄러짐", "몸통 속도", "몸통 각속도",
    ],
    "definitions_source": ("[확실] D424와 **같은 정의**를 쓴다 - 접촉은 "
                           "force_matrix_w의 ‖force‖ 최대값 > 1.0 N, 법선력은 z "
                           "성분 합, 구름은 v_c = v_원점 + ω × r로 뺀다"),
    "reference_point_rule": ("[확실] 변위의 기준점은 **각 구간의 시작 시각**에 "
                             "다시 집는다 - 창 길이가 다르면 같은 문턱도 다른 "
                             "기준이다(되풀이 ⑭)"),
    "verdict_rule": ("[확실] A(초기부터) · B(안정화 뒤) · C(회피 즉시성)를 "
                     "**따로** 판정한다. C는 이번에 재지 않으므로 `[모름]`이고 "
                     "기존 회피 성능이 유지된다고 가정하지 않는다"),
    "criteria_source": "D423 PREREGISTER_STAGE1 (문턱을 바꾸지 않는다)",
    "thresholds": dict(THRESHOLDS),
    "gpu_hours_reference": 0.04,
    "gpu_hours_rule": ("[확실] 60 s 관찰의 실제 비용을 **배선 확인 실행으로 먼저 "
                       "재고**, 측정된 모형으로 예측한 뒤 돌린다. 예측과 실측을 "
                       "모두 적는다"),
    "out_of_scope": ["PPO 재학습", "D(안정화 연장) 적용 학습", "B(단계별 보상)",
                     "GF 폐루프 실행", "회피·복귀 평가", "실물 전송"],
    "preserved": [
        "D403 논문의 수치와 판정",
        "D424의 기준·결과 파일 (덮어쓰지 않는다 - 새 파일 이름)",
        "R0clip 체크포인트와 손 관절 제한 설정",
        "기존 평가 경로 (새 깃발은 기본 꺼짐)",
    ],
    "forbidden_claims": (
        "[확실] ① 30 s 기다려 통과한 것을 '초기부터 완전 정지'로 적지 않는다 "
        "② 회피를 재지 않았으므로 회피 비퇴화를 가정하지 않는다 ③ 접촉점 "
        "미끄러짐과 발 원점 변위를 섞어 적지 않는다 ④ 창 길이가 다른 문턱을 같은 "
        "물리 기준으로 다루지 않는다 ⑤ 1시드 결과를 일반적 우월성으로 단정하지 "
        "않는다"),
}


def prereg_problems(reg: Mapping[str, Any] = PREREG) -> list[str]:
    """승인 범위를 코드가 지킨다. 흠이 있으면 **돌리지 않는다**."""
    problems: list[str] = []
    if reg.get("training") != 0:
        problems.append("학습이 들어 있다 - 승인 범위를 넘는다 (PPO 재학습 불승인)")
    if reg.get("runs") != 1:
        problems.append("본 평가가 1회가 아니다")
    if reg.get("seed") == reg.get("final_seed_forbidden"):
        problems.append("최종 평가 시드 20271119를 쓰고 있다 - 금지")
    if reg.get("hand_clip") != "on":
        problems.append("손 관절 클리핑이 ON이 아니다 - 기준 정책이 아니게 된다")
    if list(reg.get("command") or []) != [0.0, 0.0, 0.0]:
        problems.append("정지 명령이 0이 아니다")
    if reg.get("checkpoint_sha256") != CHECKPOINT_SHA256:
        problems.append("기준 정책 체크포인트가 다르다")
    if dict(reg.get("thresholds") or {}) != THRESHOLDS:
        problems.append("등록된 문턱을 바꾸고 있다 (D423 기준)")
    if int(reg.get("num_envs") or 0) < 512:
        problems.append("정지 평가가 512환경이 아니다 (되풀이 ⑤)")
    problems.extend(window_problems(reg.get("windows") or WINDOWS,
                                    float(reg.get("total_s") or TOTAL_S)))
    if not any("폐루프" in item for item in (reg.get("out_of_scope") or [])):
        problems.append("GF 폐루프를 범위 밖으로 적지 않았다")
    if not any("D403" in item for item in (reg.get("preserved") or [])):
        problems.append("D403 논문 보존을 적지 않았다")
    return problems

r"""초기 STAND 계측 M-1~M-4의 **순수 계산부** (D424). 토치가 없어도 돈다.

가장 중요한 구분 `[확실]`: **발 링크 원점의 변위 ≠ 발바닥 접촉점의 미끄러짐.**

발이 접촉면 위에서 **구르면**(발목 롤·피치) 링크 원점은 옮겨가지만 바닥에 닿은
물질점은 제자리다. 강체의 접촉점 속도는

    v_c = v_원점 + ω × r,     r = 접촉점 − 원점

이고, 평지에서 접촉점은 원점 **아래**에 있으므로 `r ≈ (0, 0, −h)`다(`h`는 원점
높이). 수평 성분만 쓰면

    v_c,xy = v_원점,xy + (ω_y·(−h)·(−1), …) = v_원점,xy + (−ω_y·h, +ω_x·h)

곧 **발목 각속도 × 지레팔**만큼이 원점 속도에 섞여 있고, 그것을 빼야 실제
미끄러짐이 남는다. `feet_slide` 보상은 원점 속도를 쓰므로 이 구분을 하지 않는다.

`[추정]` 접촉점을 "원점 바로 아래"로 잡는 것은 근사다. 발바닥이 평평하고 접촉
구역이 원점 아래에 퍼져 있을 때 맞고, 발끝·발꿈치로만 서 있으면 지레팔의 수평
성분이 빠진다. 그래서 측정에서 **발 원점 높이와 법선력**을 같이 적어 근사가
깨지는 자리를 보이게 한다.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

#: `[확실]` 과거 등록 기준(D254)과 이번 연구 목표는 **같은 물리 기준이 아니다**.
#: D254: 0.5 s 창에서 변위 ≤ 0.015 m → 허용 표류율 **30 mm/s**
#: D423: 30 s 창에서 변위 ≤ 0.015 m → 허용 표류율 **0.5 mm/s** (60배 엄격)
D254_WINDOW_S = 0.5
D423_WINDOW_S = 30.0
TRAVEL_THRESHOLD_M = 0.015


def allowed_drift_rate_mm_s(window_s: float,
                            threshold_m: float = TRAVEL_THRESHOLD_M) -> float:
    """창 길이가 다르면 같은 변위 문턱도 **다른 물리 기준**이다."""
    if window_s <= 0:
        raise ValueError("창 길이는 양수여야 한다")
    return threshold_m / window_s * 1000.0


def window_criteria_differ(a_s: float = D254_WINDOW_S,
                           b_s: float = D423_WINDOW_S,
                           threshold_m: float = TRAVEL_THRESHOLD_M) -> dict:
    """두 창의 허용 표류율과 그 비를 돌려준다 (지시서 §3)."""
    ra = allowed_drift_rate_mm_s(a_s, threshold_m)
    rb = allowed_drift_rate_mm_s(b_s, threshold_m)
    return {"window_a_s": a_s, "window_b_s": b_s,
            "threshold_m": threshold_m,
            "allowed_rate_a_mm_s": round(ra, 4),
            "allowed_rate_b_mm_s": round(rb, 4),
            "ratio": round(ra / rb, 4),
            "note": (f"[확실] 같은 변위 문턱 {threshold_m} m이라도 창이 {a_s} s면 "
                     f"{ra:.1f} mm/s를, {b_s} s면 {rb:.2f} mm/s를 허용한다 - "
                     f"**{ra / rb:.0f}배** 차이다. 동일한 물리 기준으로 다루지 않는다")}


# --------------------------------------------------------------------------- #
# M-1 발 들림
# --------------------------------------------------------------------------- #

def lift_summary(contact: Sequence[bool], dt_s: float) -> dict:
    """한 발의 접촉 시계열에서 들림 **횟수와 지속시간**을 센다.

    들림 하나 = 접촉이 끊긴 연속 구간 하나다. 창의 **첫 표본이 이미 떠 있으면**
    그것도 한 번으로 센다(언제 떴는지는 알 수 없으므로 `truncated_start`로 적는다).
    """
    rows = [bool(v) for v in contact]
    if not rows:
        raise ValueError("빈 시계열은 세지 않는다")
    runs: list[int] = []
    current = 0
    for touching in rows:
        if touching:
            if current:
                runs.append(current)
            current = 0
        else:
            current += 1
    if current:
        runs.append(current)
    return {
        "n_steps": len(rows),
        "contact_steps": sum(1 for v in rows if v),
        "contact_share": round(sum(1 for v in rows if v) / len(rows), 6),
        "lift_count": len(runs),
        "lift_steps_total": sum(runs),
        "lift_longest_ms": round(max(runs) * dt_s * 1000.0, 3) if runs else 0.0,
        "lift_median_ms": (round(sorted(runs)[len(runs) // 2] * dt_s * 1000.0, 3)
                           if runs else 0.0),
        "truncated_start": (not rows[0]),
        "truncated_end": (not rows[-1]),
    }


# --------------------------------------------------------------------------- #
# M-2 미끄러짐의 성질
# --------------------------------------------------------------------------- #

def coherence(net_vec: Sequence[float], path_len_m: float) -> float | None:
    """`‖∫v dt‖ / ∫‖v‖dt` - **한 방향으로 밀리는가, 흔들리는가**.

    1에 가까우면 줄곧 한 방향, 0에 가까우면 제자리에서 왕복이다. 경로가 0이면
    판정할 것이 없으므로 `None`이다 (규칙 5 - 0으로 바꾸지 않는다).
    """
    if path_len_m is None or path_len_m <= 0.0:
        return None
    net = math.sqrt(sum(float(v) ** 2 for v in net_vec))
    return round(min(1.0, net / float(path_len_m)), 6)


def slip_vs_rolling(origin_path_m: float, slip_path_m: float) -> dict:
    """원점이 움직인 경로 가운데 **실제 미끄러짐**과 **구름**의 몫.

    구름 몫은 두 경로의 차로 **추정**한다 `[추정]` - 두 벡터가 같은 방향이 아니면
    차가 정확한 분해는 아니기 때문이다. 그래서 비(`slip_share`)를 주된 읽을 거리로
    둔다.
    """
    if origin_path_m is None or slip_path_m is None:
        return {"slip_share": None, "rolling_path_m": None,
                "verdict": "[모름] - 경로가 없다"}
    if origin_path_m <= 0.0:
        return {"slip_share": None, "rolling_path_m": None,
                "verdict": "[모름] - 원점이 움직이지 않았다"}
    share = float(slip_path_m) / float(origin_path_m)
    if share < 0.1:
        verdict = "거의 전부 **구름**이다 - 접촉점은 제자리다"
    elif share < 0.5:
        verdict = "**구름이 우세**하지만 미끄러짐도 있다"
    elif share < 0.9:
        verdict = "**미끄러짐이 우세**하다"
    else:
        verdict = "거의 전부 **미끄러짐**이다"
    return {"slip_share": round(share, 6),
            "rolling_path_m": round(max(0.0, origin_path_m - slip_path_m), 8),
            "verdict": verdict}


# --------------------------------------------------------------------------- #
# M-3 진동
# --------------------------------------------------------------------------- #

def oscillation_hz(sign_changes: int, window_s: float) -> float:
    """부호 변화 횟수에서 **왕복 진동수**를 읽는다. 한 주기에 부호가 두 번 바뀐다."""
    if window_s <= 0:
        raise ValueError("창 길이는 양수여야 한다")
    return round(float(sign_changes) / (2.0 * float(window_s)), 4)


# --------------------------------------------------------------------------- #
# 환경 사이의 상관 - scipy 없이 스피어만
# --------------------------------------------------------------------------- #

def _ranks(values: Sequence[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: float(values[i]))
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while (j + 1 < len(order)
               and float(values[order[j + 1]]) == float(values[order[i]])):
            j += 1
        shared = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = shared
        i = j + 1
    return ranks


def spearman(x: Sequence[float], y: Sequence[float]) -> float | None:
    """순위 상관. 값이 없거나 한쪽이 상수면 `None`이다 (규칙 5)."""
    pairs = [(a, b) for a, b in zip(x, y)
             if a is not None and b is not None]
    if len(pairs) < 3:
        return None
    xs, ys = [p[0] for p in pairs], [p[1] for p in pairs]
    rx, ry = _ranks(xs), _ranks(ys)
    n = len(rx)
    mx, my = sum(rx) / n, sum(ry) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sxx = sum((a - mx) ** 2 for a in rx)
    syy = sum((b - my) ** 2 for b in ry)
    if sxx <= 0 or syy <= 0:
        return None
    return round(sxy / math.sqrt(sxx * syy), 6)


def correlation_table(rows: dict[str, Sequence[float]],
                      target: str) -> list[dict]:
    """`target`과 나머지 양들의 순위 상관을 센 표. 큰 것부터."""
    if target not in rows:
        raise KeyError(f"모르는 양: {target}")
    out = []
    for name, values in rows.items():
        if name == target:
            continue
        rho = spearman(rows[target], values)
        out.append({"quantity": name, "spearman": rho,
                    "n": sum(1 for a, b in zip(rows[target], values)
                             if a is not None and b is not None)})
    out.sort(key=lambda r: (r["spearman"] is None,
                            -abs(r["spearman"] or 0.0)))
    return out


# --------------------------------------------------------------------------- #
# 지시서 §3 - 다섯 가지를 **따로** 보고한다
# --------------------------------------------------------------------------- #

def separated_report(both_contact_share: Sequence[float],
                     per_foot_lift_counts: Sequence[Sequence[int]],
                     contact_slip_m: Sequence[float],
                     origin_disp_m: Sequence[float],
                     base_speed_m_s: Sequence[float],
                     base_ang_rms: Sequence[float]) -> dict:
    """양발 접촉 · 발별 들림 · **접촉점 미끄러짐** · **원점 변위** · 몸통 운동.

    섞어 적으면 안 되는 다섯이다 - 특히 뒤의 두 개는 **다른 양**이다.
    """
    n = len(both_contact_share)
    for name, seq in (("per_foot_lift_counts", per_foot_lift_counts),
                      ("contact_slip_m", contact_slip_m),
                      ("origin_disp_m", origin_disp_m),
                      ("base_speed_m_s", base_speed_m_s),
                      ("base_ang_rms", base_ang_rms)):
        if len(seq) != n:
            raise ValueError(f"{name}의 환경 수가 다르다: {len(seq)} 대 {n}")

    def stats(seq):
        vals = sorted(float(v) for v in seq if v is not None)
        missing = sum(1 for v in seq if v is None)
        if not vals:
            return {"median": None, "p95": None, "max": None,
                    "n_missing": missing, "n": len(seq)}
        return {"median": round(vals[len(vals) // 2], 8),
                "p95": round(vals[min(len(vals) - 1, int(0.95 * len(vals)))], 8),
                "max": round(vals[-1], 8),
                "n_missing": missing, "n": len(seq)}

    lift_free = sum(1 for counts in per_foot_lift_counts
                    if sum(int(c) for c in counts) == 0)
    return {
        "n_envs": n,
        "both_contact_kept_envs": sum(1 for v in both_contact_share
                                      if float(v) >= 1.0),
        "both_contact_share": stats(both_contact_share),
        "lift_free_envs": lift_free,
        "lift_free_share": round(lift_free / n, 6) if n else None,
        "total_lifts": sum(int(c) for counts in per_foot_lift_counts
                           for c in counts),
        "contact_point_slip_m": stats(contact_slip_m),
        "foot_origin_max_displacement_m": stats(origin_disp_m),
        "base_speed_m_s": stats(base_speed_m_s),
        "base_ang_vel_rms_rad_s": stats(base_ang_rms),
        "note": ("[확실] `contact_point_slip_m`과 "
                 "`foot_origin_max_displacement_m`은 **다른 양**이다 - 전자는 "
                 "접촉 중 바닥 위를 실제로 미끄러진 경로, 후자는 링크 원점이 창 "
                 "시작점에서 벗어난 최대 거리(발이 구르기만 해도 커진다)"),
    }


# --------------------------------------------------------------------------- #
# 미끄러짐의 **기하** - 보폭 변화인가 몸 전체 표류인가
# --------------------------------------------------------------------------- #

def slip_geometry(net_vectors: Sequence[Sequence[Sequence[float]]]) -> dict:
    """두 발의 순 미끄러짐 벡터 사이 각으로 무엇이 일어났는지 가른다.

    `net_vectors[환경][발][xy]`. 좌표계와 무관한 판정이다 - 두 벡터의 사잇각만
    쓰므로 몸통 요가 환경마다 달라도 상관없다 `[확실]`.

    - 0°에 가까움 → 두 발이 **같은 방향**으로 간다 = 몸 전체가 표류한다
    - 180°에 가까움 → **서로 반대**로 간다 = **보폭이 변한다**(벌어지거나 모인다)
    """
    angles, parallel_share, left, right = [], [], [], []
    for row in net_vectors:
        if len(row) != 2:
            raise ValueError("발이 두 개여야 한다")
        l, r = [float(c) for c in row[0]], [float(c) for c in row[1]]
        nl = math.hypot(*l)
        nr = math.hypot(*r)
        left.append(nl)
        right.append(nr)
        if nl < 1e-12 or nr < 1e-12:
            continue
        cos = (l[0] * r[0] + l[1] * r[1]) / (nl * nr)
        angles.append(math.degrees(math.acos(max(-1.0, min(1.0, cos)))))
        same = math.hypot(l[0] + r[0], l[1] + r[1])
        opp = math.hypot(l[0] - r[0], l[1] - r[1])
        if same + opp > 0:
            parallel_share.append(same / (same + opp))
    if not angles:
        return {"n": len(net_vectors), "angle_median_deg": None,
                "verdict": "[모름] - 순 미끄러짐이 0이다"}
    med = sorted(angles)[len(angles) // 2]
    verdict = ("**보폭 변화** - 두 발이 서로 반대로 미끄러진다"
               if med > 135.0 else
               "**몸 전체 표류** - 두 발이 같은 방향으로 미끄러진다"
               if med < 45.0 else
               "[불확실] - 평행도 반대도 아니다")
    return {
        "n": len(net_vectors), "n_measured": len(angles),
        "angle_median_deg": round(med, 3),
        "angle_p5_deg": round(sorted(angles)[int(0.05 * len(angles))], 3),
        "angle_p95_deg": round(sorted(angles)[int(0.95 * len(angles))], 3),
        "parallel_share_median": (round(sorted(parallel_share)[
            len(parallel_share) // 2], 6) if parallel_share else None),
        "left_net_m_median": round(sorted(left)[len(left) // 2], 8),
        "right_net_m_median": round(sorted(right)[len(right) // 2], 8),
        "verdict": verdict,
        "note": ("[모름] 벌어지는지 모이는지의 **부호**는 가릴 수 없다 - 발의 "
                 "위치를 적지 않고 변위만 적었다. 다음 계측에서 발 xy를 창 "
                 "시작점과 함께 적으면 한 줄로 갈린다"),
    }


def slip_decay(slip_mm_s: Sequence[float], window_s: float,
               segments: int = 6) -> dict:
    """미끄러짐이 **가라앉는가**. 가라앉으면 과도응답이고, 일정하면 정상 상태다.

    구간 평균이 단조 감소하면 지수 감쇠로 **추정**해 시간상수를 센다 `[추정]` -
    감쇠가 지수꼴이라는 보장은 없고, 창(30 s)이 시간상수보다 짧으면 외삽이다.
    """
    rows = [float(v) for v in slip_mm_s]
    if len(rows) < segments or segments < 2:
        raise ValueError("구간을 나눌 표본이 모자란다")
    k = len(rows) // segments
    means = [sum(rows[i * k:(i + 1) * k]) / k for i in range(segments)]
    monotone = all(b <= a for a, b in zip(means, means[1:]))
    first, last = means[0], means[-1]
    span = window_s * (segments - 1) / segments
    tau = None
    if monotone and last > 0 and first > last:
        tau = round(span / math.log(first / last), 2)
    return {
        "segment_means_mm_s": [round(v, 5) for v in means],
        "segment_s": round(window_s / segments, 3),
        "monotone_decay": monotone,
        "first_mm_s": round(first, 5), "last_mm_s": round(last, 5),
        "decay_ratio": round(last / first, 6) if first > 0 else None,
        "time_constant_s": tau,
        "window_s": window_s,
        "verdict": (
            f"**끝나지 않은 과도응답** - 단조 감쇠하고 시간상수 {tau} s가 창 "
            f"{window_s} s보다 길다 `[추정]`" if tau and tau > window_s else
            f"**과도응답이고 창 안에서 거의 끝난다** (시간상수 {tau} s)"
            if tau else
            "[불확실] - 단조 감쇠가 아니다. 정상 상태 미끄러짐일 수 있다"),
    }

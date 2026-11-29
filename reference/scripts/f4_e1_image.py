"""D439 E1 - RTX 머리 카메라 영상에서 **지평선(바닥 끝)**과 **공**을 읽는 순수 함수 (numpy만, CPU 시험).

영상 규약 `[확실]`: 160×120, 행 0이 위, 화소 중심이 정수 좌표(cx = 79.5 · cy = 59.5).
GF 입력 영역 = 상단 55행(`src/encoder/features.py:CLOSED_LOOP_ROWS`, 행 0~54).

지평선 `[확실: 정의]`: 하늘(밝은 균일 배경)과 바닥의 경계. 카메라 먼 자르기 면이 60 m라서
보이는 경계는 **참 지평선보다 아래**에 있다(깊이 60 m의 바닥) - 광축 고도로 되돌리는 식은
`f4_r0clip_profile.axis_elevation_from_edge`가 맡는다.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

GF_ROWS = 55
SKY_ROWS = 10


def gray(rgb: np.ndarray) -> np.ndarray:
    """f3_capture와 같은 회색조: RGB 평균 (uint8 자르기 전 실수)."""
    return np.asarray(rgb, dtype=np.float64)[..., :3].mean(axis=-1)


def column_edge(profile: Sequence[float], *, jump: float = 8.0) -> float | None:
    """한 열의 위→아래 밝기에서 하늘→바닥 경계의 **부분 화소 행**(면적 비율 합). 없으면 None.

    하늘 = 위 10행 중앙값. 처음으로 하늘에서 `jump`보다 벗어나는 행 i0을 찾고, 바닥 = i0+2..i0+8 중앙값,
    경계 근처 화소의 하늘 몫을 더해 경계 자리를 돌려준다.
    """
    g = np.asarray(profile, dtype=np.float64)
    if g.size < SKY_ROWS + 10:
        return None
    sky = float(np.median(g[:SKY_ROWS]))
    off = np.nonzero(np.abs(g[SKY_ROWS:] - sky) > jump)[0]
    if off.size == 0:
        return None
    i0 = int(off[0]) + SKY_ROWS
    if i0 + 8 > g.size:
        return None
    floor = float(np.median(g[i0 + 2:i0 + 8]))
    if abs(floor - sky) <= jump:
        return None
    # 면적 비율 합: 화소 v가 [v−½, v+½]를 덮고 그중 하늘 몫이 (g−바닥)/(하늘−바닥)이면
    # 경계 = (lo − ½) + Σ 하늘 몫 (lo..hi). 화소 중심 사이 선형 보간은 ±0.1행 치우친다 (D439 시험)
    lo, hi = max(0, i0 - 3), min(g.size - 1, i0 + 2)
    frac = np.clip((g[lo:hi + 1] - floor) / (sky - floor), 0.0, 1.0)
    return (lo - 0.5) + float(frac.sum())


def horizon_fit(img_gray: np.ndarray, *, cx: float = 79.5, cols: Sequence[int] | None = None,
                min_cols: int = 20) -> dict | None:
    """열마다 경계를 찾아 직선 v = a + b·(u − cx)로 맞춘다. 가운데 행 a와 기울기, 잔차를 돌려준다."""
    img = np.asarray(img_gray, dtype=np.float64)
    h, w = img.shape
    cols = list(range(w)) if cols is None else list(cols)
    us, vs = [], []
    for u in cols:
        v = column_edge(img[:, u])
        if v is not None:
            us.append(u)
            vs.append(v)
    if len(us) < min_cols:
        return None
    us_a, vs_a = np.array(us, float), np.array(vs, float)
    # 공·자기 몸이 끼운 열을 거른다: 중앙값에서 3행 넘게 떨어진 열은 뺀다
    keep = np.abs(vs_a - np.median(vs_a)) <= 3.0
    if keep.sum() < min_cols:
        return None
    A = np.stack([np.ones(keep.sum()), us_a[keep] - cx], axis=1)
    coef, *_ = np.linalg.lstsq(A, vs_a[keep], rcond=None)
    resid = vs_a[keep] - A @ coef
    return {"row_at_cx": float(coef[0]), "slope_rows_per_col": float(coef[1]),
            "roll_deg": float(math.degrees(math.atan(coef[1]))),
            "cols_used": int(keep.sum()), "cols_found": len(us),
            "resid_rms": float(np.sqrt(np.mean(resid ** 2)))}


def ball_mask(rgb: np.ndarray, *, rb: int = 40, rg: int = 10) -> np.ndarray:
    """주황 공(0.85, 0.35, 0.10) 화소: R−B > rb 이고 R−G > rg. 회색 바닥·흰 하늘·회색 몸은 R≈G≈B다."""
    a = np.asarray(rgb, dtype=np.int32)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    return ((r - b) > rb) & ((r - g) > rg)


def ball_stats(mask: np.ndarray, gray_img: np.ndarray | None = None) -> dict:
    """공 덩어리의 화소 수 · 무게중심 · 위아래 행 · GF 영역(행 0~54) 안 화소 수 · (선택) 회색 대비."""
    m = np.asarray(mask, bool)
    vv, uu = np.nonzero(m)
    out = {"pixels": int(vv.size)}
    if vv.size == 0:
        out.update({"u": None, "v": None, "v_min": None, "v_max": None, "in_gf_pixels": 0,
                    "centroid_in_gf": False})
        return out
    out.update({"u": float(uu.mean()), "v": float(vv.mean()), "v_min": int(vv.min()),
                "v_max": int(vv.max()), "in_gf_pixels": int((vv < GF_ROWS).sum()),
                "centroid_in_gf": bool(vv.mean() < GF_ROWS - 0.5)})
    if gray_img is not None:
        g = np.asarray(gray_img, float)
        ring = _ring(m)
        out["gray_ball"] = float(g[m].mean())
        out["gray_ring"] = float(g[ring].mean()) if ring.any() else None
        out["gray_contrast"] = (None if out["gray_ring"] is None
                                else float(out["gray_ball"] - out["gray_ring"]))
    return out


def _ring(m: np.ndarray, width: int = 2) -> np.ndarray:
    d = m.copy()
    for _ in range(width):
        e = d.copy()
        e[1:] |= d[:-1]
        e[:-1] |= d[1:]
        e[:, 1:] |= d[:, :-1]
        e[:, :-1] |= d[:, 1:]
        d = e
    return d & ~m


def first_index(flags: Sequence[bool]) -> int | None:
    for i, f in enumerate(flags):
        if f:
            return i
    return None


def last_index(flags: Sequence[bool]) -> int | None:
    idx = None
    for i, f in enumerate(flags):
        if f:
            idx = i
    return idx


def pick_correction(rows: dict, *, cy: float, tol_rows: float = 2.0, spread_rows: float = 4.0) -> dict:
    """사전등록 규칙 (D439): 후보마다 지평선 행 중앙값 |m − cy| ≤ 2 이고 환경 간 p05~p95 폭 ≤ 4인 것 가운데
    |m − cy|가 가장 작은 후보. 통과가 없으면 None (멈춤 - 결과를 보고 규칙을 바꾸지 않는다)."""
    table = {}
    for c, r in rows.items():
        if r is None or r.get("median") is None:
            table[c] = {"pass": False, "why": "측정 없음"}
            continue
        off = float(r["median"]) - float(cy)
        width = float(r["p95"]) - float(r["p05"])
        table[c] = {"offset_rows": off, "spread_rows": width,
                    "pass": abs(off) <= tol_rows and width <= spread_rows}
    ok = [c for c, t in table.items() if t["pass"]]
    chosen = min(ok, key=lambda c: abs(table[c]["offset_rows"])) if ok else None
    return {"table": table, "chosen": chosen, "rule": f"|중앙값−cy| ≤ {tol_rows} · p05~p95 ≤ {spread_rows}"}

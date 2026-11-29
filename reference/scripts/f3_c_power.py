"""실험 C 판별력과 공 수 배분 (D311). 세션 임시 계산기를 저장소로 옮긴 것이다.

- **칸별 예상 회피율 p̂** = 감지기 경보의 남은 시간을 공마다 실험 A의 회피율-선행
  곡선에 넣어 평균한 값 × 방향 정답률. 경보가 없는 공은 **회피율 0으로 분모에 남는다**
  (규칙 5). 0.43 문턱은 쓰지 않는다 (사용자 지시, D311).
- **바닥 칸**(D287) = 1.7°에 처음 닿는 순간 오라클 경보(D ≤ d\\*이므로 선행 = D/v)일 때
  A 곡선의 예상 회피율 < 0.05. **감지기 값은 쓰지 않는다** - p̂는 공 수 산정용이고
  칸 제외용이 아니다 (D286·D287).
- **반폭** = 1.96 · √(Σ[a(1−a) + b(1−b)] · (1 − ρ) / (k² n)), 짝 상관 ρ = 0.5 가정 `[추정]`.

    python scripts/f3_c_power.py --clip-records reports/f3_clip_records_v5c_pooled_fa010.json
"""

from __future__ import annotations

import collections
import json
import math
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

LAYERS = ("d4p4", "d5p4", "d6p4", "d7p4")
DIST = {"d4p4": 4.4, "d5p4": 5.4, "d6p4": 6.4, "d7p4": 7.4}
AIMS = ((0.15, "필요 0.22"), (0.0, "필요 0.37"))
SPEED_M_S = 10.0
FLOOR_AVOID = 0.05                 # D287
PAIR_CORR = 0.5                    # 짝 상관 가정 (D269)
A_REPORTS = ("reports/f3_expA_fixed.json", "reports/f3_expA_fine.json",
             "reports/f3_expA_t90.json")
_TAG = re.compile(r"^(d\dp\d)_")


def avoid_curve(paths=A_REPORTS, root: Path = PROJECT_ROOT) -> dict:
    """조준 조건별 회피율(= 1 − 피격) 곡선: 선행 → 회피율. 격자를 합친다."""
    out: dict = {0.15: {}, 0.0: {}}
    for path in paths:
        data = json.loads((root / path).read_text(encoding="utf-8"))
        for cell in data["cells"].values():
            out[cell["aim_offset_m"]][round(cell["lead_s"], 3)] = 1.0 - cell["hit_rate"]
    return {k: dict(sorted(v.items())) for k, v in out.items()}


def interp(curve: dict, lead: float) -> float:
    """선형 보간. 격자 밖은 **외삽하지 않고** 가장 가까운 끝점 (D287)."""
    xs = sorted(curve)
    if lead <= xs[0]:
        return curve[xs[0]]
    if lead >= xs[-1]:
        return curve[xs[-1]]
    for a, b in zip(xs, xs[1:]):
        if a <= lead <= b:
            return curve[a] + (curve[b] - curve[a]) * (lead - a) / (b - a)
    return curve[xs[-1]]


def clip_table(rows) -> dict:
    """(감지기, 층) → 공 있는 클립 줄."""
    by = collections.defaultdict(list)
    for row in rows:
        found = _TAG.match(row["clip_id"])
        if found and row["has_ball"]:
            by[(row["detector"], found.group(1))].append(row)
    return by


def phat(group, curve) -> tuple:
    """(p̂, 몸 쪽 평균, 방향 정답률, 공 수). 경보 없는 공은 0으로 분모에 남는다."""
    if not group:
        return None, None, None, 0
    vals = [0.0 if r.get("remaining_s") is None else interp(curve, float(r["remaining_s"]))
            for r in group]
    judged = [r for r in group if r.get("alarmed") and not r.get("frontal")
              and r.get("direction_correct") is not None]
    acc = (sum(1 for r in judged if r["direction_correct"]) / len(judged)) if judged else None
    body = sum(vals) / len(vals)
    return body * (acc or 0.0), body, acc, len(group)


def floor_cells(curve) -> list:
    """D287 바닥 칸 판정 - A 곡선만 쓴다."""
    rows = []
    for layer in LAYERS:
        lead = DIST[layer] / SPEED_M_S
        for off, _ in AIMS:
            avoid = interp(curve[off], lead)
            rows.append({"layer": layer, "aim_offset_m": off,
                         "oracle_lead_s": round(lead, 3),
                         "expected_avoid": round(avoid, 4),
                         "floor": avoid < FLOOR_AVOID})
    return rows


def halfwidth(ps_a, ps_b, n_per_cell: int, corr: float = PAIR_CORR) -> float:
    k = len(ps_a)
    var = sum(a * (1 - a) + b * (1 - b) for a, b in zip(ps_a, ps_b))
    return 1.96 * math.sqrt(var * (1 - corr) / (k * k * n_per_cell))


def need_n(ps_a, ps_b, gap: float, corr: float = PAIR_CORR) -> int | None:
    """반폭 = 차/2가 되는 칸당 공 수."""
    if gap <= 0:
        return None
    k = len(ps_a)
    var = sum(a * (1 - a) + b * (1 - b) for a, b in zip(ps_a, ps_b))
    return math.ceil(1.96 ** 2 * var * (1 - corr) / (k * k * (gap / 2) ** 2))


def wilson(k: int, n: int) -> tuple | None:
    """이항 95 % 윌슨 구간."""
    if not n:
        return None
    z, p = 1.96, k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)


def power(clip_rows, curve, n_per_cell: int = 575) -> dict:
    """D311의 세 묶음(실행 8칸 · H2 7칸 · 보조 4칸) 판별력."""
    by = clip_table(clip_rows)
    est = {}
    for det in ("circuit_pattern", "circuit_shuffled"):
        for layer in LAYERS:
            for off, _ in AIMS:
                est[(det, layer, off)] = phat(by[(det, layer)], curve[off])[0]
    floors = {(r["layer"], r["aim_offset_m"]) for r in floor_cells(curve) if r["floor"]}
    groups = {
        "run_8": [(L, off) for off, _ in AIMS for L in LAYERS],
        "h2_7": [(L, off) for off, _ in AIMS for L in LAYERS if (L, off) not in floors],
        "secondary_4": [(L, off) for off, _ in AIMS for L in ("d6p4", "d7p4")],
    }
    out = {"floors": sorted(floors), "n_per_cell": n_per_cell}
    for name, cells in groups.items():
        pa = [est[("circuit_pattern", L, off)] for L, off in cells]
        pb = [est[("circuit_shuffled", L, off)] for L, off in cells]
        gap = abs(sum(a - b for a, b in zip(pa, pb)) / len(pa))
        hw = halfwidth(pa, pb, n_per_cell)
        out[name] = {"cells": len(cells), "gap": round(gap, 4),
                     "halfwidth": round(hw, 4), "sufficient": hw < gap / 2,
                     "need_n": need_n(pa, pb, gap)}
    return out


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="실험 C 판별력 (D311)")
    parser.add_argument("--clip-records", dest="clip_records", required=True)
    parser.add_argument("--n-per-cell", dest="n", type=int, default=575)
    args = parser.parse_args(argv)
    rows = json.loads(Path(args.clip_records).read_text(encoding="utf-8"))["rows"]
    curve = avoid_curve()
    for row in floor_cells(curve):
        print(f"  {DIST[row['layer']]} m · 오프셋 {row['aim_offset_m']:.2f} · "
              f"선행 {row['oracle_lead_s']} s · 예상 회피 {row['expected_avoid']:.4f}"
              f"{'  → 바닥' if row['floor'] else ''}")
    result = power(rows, curve, args.n)
    for name in ("run_8", "h2_7", "secondary_4"):
        r = result[name]
        print(f"{name}: {r['cells']}칸 · 반폭 {r['halfwidth']:.4f} · 예상 차 {r['gap']:.4f} "
              f"→ {'충분' if r['sufficient'] else '부족'} (반폭 = 차/2인 공/칸 ≈ {r['need_n']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

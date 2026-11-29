"""D460: 추론 단위별 불확실성 — 이항(공) 대 환경 군집 대 실현 (읽기만 · 사후 민감도).

왜 있는가 `[확실]`: 원고의 주 표는 **공 단위** 구간을 싣고, 환경 군집 구간은 짝 차와
2 × 2에만 있다. 이 글은 **같은 기록**으로 (ㄱ) 수준값(회피율)의 이항 구간과 환경 군집
구간, (ㄴ) 짝 차의 두 구간, (ㄷ) 계열 실현 단위 구간을 한자리에 모아 **무엇이 무엇을
재는지** 가른다. **등록 분석을 대체하지 않는다** — 등록 값은 그대로 두고 사후 민감도로만
적는다(원고 표기도 그렇게 한다).

입력: `reports/f3_*records_*.json`(기존 폐루프 기록) · `reports/p0/paired_reanalysis.json` ·
`reports/p0/p0_5_factorial.json` · `reports/p0/family_stats.json`.
출력: `reports/d460/cluster_stats.json`
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
REPORTS = ROOT / "reports"
OUT = REPORTS / "d460"
BOOT = 10_000
SEED = 20291101

from scripts.p0_5_factorial import ARMS, ORDER, verdict_cells  # noqa: E402


def wilson(k: int, n: int, z: float = 1.959963985) -> tuple[float, float]:
    """이항 95 % 구간 (공을 독립 시행으로 볼 때). `f1_logic._wilson`과 같은 식."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (centre - half, centre + half)


def load(arm: str, cell: str) -> list[dict]:
    name, tag = ARMS[arm][0], ARMS[arm][1]
    path = REPORTS / name.format(cell)
    if not path.is_file():
        return []
    rows = json.loads(path.read_text(encoding="utf-8")).get("rows", [])
    return [r for r in rows if r.get("detector") == tag and r.get("has_ball")]


def env_cluster_ci(values: np.ndarray, envs: np.ndarray, *, iters: int = BOOT,
                   seed: int = SEED) -> tuple[float, float]:
    """환경을 재표집하는 군집 부트스트랩 (한 환경의 공은 로봇 상태를 물려받는다)."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(envs)
    boots = []
    for _ in range(iters):
        pick = rng.integers(0, uniq.size, uniq.size)
        chosen = np.concatenate([values[envs == uniq[i]] for i in pick])
        boots.append(float(chosen.mean()))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(lo), float(hi)


def main() -> int:
    cells = verdict_cells()
    out: dict = {"stage": "d460_cluster_stats",
                 "note": ("[확실] 사후 민감도다. 등록 분석(공 단위 구간 · 2 × 2 효과)을 "
                          "대체하지 않는다"),
                 "registered_cells": cells, "bootstrap": {"iters": BOOT, "seed": SEED},
                 "levels": {}}
    for arm in ORDER:
        hits = []
        envs = []
        per_cell = {}
        for cell in cells:
            rows = load(arm, cell)
            if not rows:
                per_cell[cell] = None
                continue
            dodged = np.array([0.0 if r.get("hit") else 1.0 for r in rows])
            env = np.array([int(r["env_id"]) for r in rows])
            per_cell[cell] = {"n_ball": int(dodged.size),
                              "dodge": round(float(dodged.mean()), 4)}
            hits.append(dodged)
            envs.append(env)
        if not hits:
            out["levels"][arm] = {"status": "[모름] 기록 파일이 없다"}
            continue
        allv = np.concatenate(hits)
        alle = np.concatenate(envs)
        k, n = int(allv.sum()), int(allv.size)
        wl, wh = wilson(k, n)
        el, eh = env_cluster_ci(allv, alle)
        out["levels"][arm] = {
            "label": ARMS[arm][4], "n_ball": n, "n_env": int(np.unique(alle).size),
            "dodge_pooled": round(k / n, 4),
            "binomial_wilson95": [round(wl, 4), round(wh, 4)],
            "env_cluster_boot95": [round(el, 4), round(eh, 4)],
            "width_ratio_cluster_over_binomial": round((eh - el) / (wh - wl), 3),
            "per_cell": per_cell,
            "note": ("[확실] 분모는 공, 군집 단위는 환경이다. 칸을 모아 센 값이라 "
                     "원고의 칸 평균(표 4~7)과 집계 단위가 다르다"),
        }
    # 짝 차의 두 구간 (기존 계산을 그대로 읽어 요약)
    pr = json.loads((REPORTS / "p0/paired_reanalysis.json").read_text(encoding="utf-8"))
    pairs = pr["pairs"]
    pairs = pairs if isinstance(pairs, list) else list(pairs.values())
    rows = []
    for p in pairs:
        s = p.get("stats", p)
        a, b = s.get("cell_mean_ci95_pairboot"), s.get("cell_mean_ci95_envboot")
        if a is None or b is None:
            rows.append({"label": p.get("label"), "status": "[모름] 짝 복원 불가 (D403)"})
            continue
        rows.append({"label": p.get("label"), "point": s.get("cell_mean"),
                     "pair_boot95": a, "env_boot95": b,
                     "excludes_zero_pair": bool(a[0] > 0 or a[1] < 0),
                     "excludes_zero_env": bool(b[0] > 0 or b[1] < 0),
                     "width_ratio": round((b[1] - b[0]) / (a[1] - a[0]), 3)})
    usable = [r for r in rows if "point" in r]
    out["paired_differences"] = {
        "n_arms": len(rows), "n_recomputable": len(usable),
        "verdict_changes": sum(1 for r in usable
                               if r["excludes_zero_pair"] != r["excludes_zero_env"]),
        "width_ratio_median": round(float(np.median([r["width_ratio"] for r in usable])), 3),
        "rows": rows}
    # 2 × 2 등록 효과와 사후 환경 군집 구간
    fac = json.loads((REPORTS / "p0/p0_5_factorial.json").read_text(encoding="utf-8"))
    out["factorial_2x2"] = fac.get("effects", fac)
    # 계열 실현 단위
    fam = json.loads((REPORTS / "p0/family_stats.json").read_text(encoding="utf-8"))
    out["family_realisation_level"] = fam.get("families", fam)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "cluster_stats.json").write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                            encoding="utf-8")
    for arm, rec in out["levels"].items():
        if "dodge_pooled" not in rec:
            print(f"{arm:10s} {rec['status']}")
            continue
        print(f"{arm:10s} n={rec['n_ball']:5d} env={rec['n_env']:3d} "
              f"dodge {rec['dodge_pooled']:.4f} 이항 {rec['binomial_wilson95']} "
              f"군집 {rec['env_cluster_boot95']} 폭비 {rec['width_ratio_cluster_over_binomial']}")
    pd_ = out["paired_differences"]
    print(f"짝 차: 재계산 가능 {pd_['n_recomputable']}/{pd_['n_arms']} · 판정 변경 "
          f"{pd_['verdict_changes']}건 · 폭 비 중앙 {pd_['width_ratio_median']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

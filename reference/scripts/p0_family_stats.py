"""P1-1 · P1-2: **실현 사이 분산**과 필요 표본 수 (지도교수 1차 심사).

왜 있는가 `[확실]`: 지금 논문의 배선 판정은 계열마다 **실현 5개**다. 각 실현의 구간은
공을 재표집해 낸 것이라 **그 실현 안의** 불확실성만 담고, "이 계열이 원래 배선과
다른가"라는 물음에는 **실현 사이 분산**이 들어가야 한다. 여기서는 기존 짝 재분석 값
(`reports/p0/paired_reanalysis.json`)만 읽어 계열별로 다음을 낸다.

1. 실현 5개의 칸 평균 차 - 평균 · 표준편차 · 범위
2. 실현을 표본으로 본 **t 구간**(자유도 4)과 공을 표본으로 본 구간의 비교
3. 다중 비교 - 15개 배선 쌍에 대한 본페로니 조정 수준에서도 0을 제외하는가
4. 검출하려는 효과 크기별 **필요 실현 수** (관측된 실현 사이 표준편차 기준)

새 측정은 없다 `[확실]`. 숫자는 모두 이미 있는 짝 재분석에서 온다.

    python scripts/p0_family_stats.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PAIRED = PROJECT_ROOT / "reports" / "p0" / "paired_reanalysis.json"
OUT_JSON = PROJECT_ROOT / "reports" / "p0" / "family_stats.json"
OUT_MD = PROJECT_ROOT / "reports" / "p0" / "family_stats.md"

FAMILIES = {
    "global": ("전역 섞기 (좌우 분리 깸 + 가중치 전역 순열)",
               [f"circuit_gf-circuit_shuffled_gf_s{s}" for s in (1, 2, 3, 4, 5)]),
    "keepw": ("가중치 보존 전역 섞기 (좌우 분리만 깸)",
              [f"circuit_gf-circuit_keepw_gf_s{s}" for s in (1, 2, 3, 4, 5)]),
    "hemi": ("반구 보존 섞기 (좌우 분리 지킴)",
             [f"circuit_gf-circuit_hemi_gf_s{s}" for s in (1, 2, 3, 4, 5)]),
}
#: 같은 가설 묶음에서 본 배선 쌍 수 (전역 5 + 가중치 보존 5 + 반구 보존 5)
N_WIRING_PAIRS = 15
#: t 분포 양쪽 2.5 % 값 (자유도 1~9). `scipy` 없이 쓰려고 표로 둔다 `[확실: 표준표]`.
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
        6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def normal_quantile(p: float) -> float:
    """표준정규 분위수 (Acklam 근사 대신 `math.erf` 역산 - 이분법으로 충분하다)."""
    lo, hi = -10.0, 10.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if 0.5 * (1 + math.erf(mid / math.sqrt(2))) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def needed_realisations(sd: float, effect: float, *, alpha=0.05, power=0.8) -> int:
    """한 표본 t 검정에 가까운 어림 (정규 근사 + 자유도 보정 반복) `[추정]`."""
    if sd <= 0 or effect <= 0:
        return 0
    z_a, z_b = normal_quantile(1 - alpha / 2), normal_quantile(power)
    n = max(2, math.ceil(((z_a + z_b) * sd / effect) ** 2))
    for _ in range(50):
        df = max(1, n - 1)
        t_a = T975.get(df, z_a)
        n_new = max(2, math.ceil(((t_a + z_b) * sd / effect) ** 2))
        if n_new == n:
            break
        n = n_new
    return int(n)


def main() -> int:
    paired = json.loads(PAIRED.read_text(encoding="utf-8"))["pairs"]
    out, lines = {}, []
    lines += ["# P1-1 · P1-2 계열 통계 (실현을 표본으로 본다)", "",
              "값은 모두 짝 재분석(같은 공)의 칸 평균 차다. 양수 = 원래 배선이 더 피한다.", ""]
    lines += ["| 계열 | 실현 | 평균 | 표준편차 | 최소 | 최대 | 실현 t 구간 95% |"
              " 0 제외(실현) | 0 제외(공, 모든 실현) | 본페로니 0 제외 |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for key, (label, pair_keys) in FAMILIES.items():
        vals, ball_ci, bonf = [], [], []
        for pk in pair_keys:
            rec = paired[pk]
            s = rec["stats"]
            vals.append(s["cell_mean"])
            lo, hi = s["cell_mean_ci95_pairboot"]
            ball_ci.append(not (lo <= 0 <= hi))
            #: 본페로니: 15쌍이므로 각 쌍의 수준을 0.05/15로 본다. 짝 부트스트랩
            #: 분포의 해당 분위수 대신, 보수적으로 **맥니마 연속성 보정 카이제곱**을
            #: 쓴다 - 자유도 1에서 0.05/15에 해당하는 값은 10.27이다 `[확실: 표준표]`.
            chi = s["mcnemar_chi2_cc"]
            bonf.append(bool(chi is not None and chi > 10.27))
        arr = np.asarray(vals, dtype=float)
        n = arr.size
        sd = float(arr.std(ddof=1))
        se = sd / math.sqrt(n)
        t = T975[n - 1]
        ci = (round(float(arr.mean() - t * se), 4), round(float(arr.mean() + t * se), 4))
        out[key] = {
            "label": label, "n_realisations": n,
            "values": [round(v, 4) for v in vals],
            "mean": round(float(arr.mean()), 4), "sd_between_realisations": round(sd, 4),
            "min": round(float(arr.min()), 4), "max": round(float(arr.max()), 4),
            "t_ci95_over_realisations": ci,
            "excludes_zero_realisation_level": not (ci[0] <= 0 <= ci[1]),
            "excludes_zero_ball_level_all": all(ball_ci),
            "excludes_zero_bonferroni_mcnemar": all(bonf),
            "needed_n_for_effects": {
                str(e): needed_realisations(sd, e)
                for e in (0.02, 0.03, 0.05, 0.10)},
        }
        lines.append(
            f"| {label} | {n} | {arr.mean():+.4f} | {sd:.4f} | {arr.min():+.4f} | "
            f"{arr.max():+.4f} | [{ci[0]:+.4f}, {ci[1]:+.4f}] | "
            f"{'예' if out[key]['excludes_zero_realisation_level'] else '아니오'} | "
            f"{'예' if all(ball_ci) else '아니오'} | "
            f"{'예' if all(bonf) else '아니오'} |")

    lines += ["", "## 필요 실현 수 (관측된 실현 사이 표준편차 기준, 검정력 0.8 · 양쪽 0.05)",
              "", "| 계열 | 실현 사이 SD | 0.02 | 0.03 | 0.05 | 0.10 |", "|---|---|---|---|---|---|"]
    for key, rec in out.items():
        nd = rec["needed_n_for_effects"]
        lines.append(f"| {rec['label']} | {rec['sd_between_realisations']:.4f} | "
                     f"{nd['0.02']} | {nd['0.03']} | {nd['0.05']} | {nd['0.1']} |")

    #: 계열끼리의 비교 - 가중치 보존(좌우 분리만 깸)이 전역(둘 다 깸)의 몇 할인가.
    g = np.asarray(out["global"]["values"]); k = np.asarray(out["keepw"]["values"])
    share = float(k.mean() / g.mean()) if g.mean() else None
    #: 시드별 비도 **쓸 수 있다** `[확실: 실측 2026-11-16]`. 같은 시드의 전역 섞기와
    #: 가중치 보존 섞기는 `shuffle_edges`의 같은 이중 간선 교환을 거치므로 **위상이
    #: 간선 순서까지 같고** 가중치 배치만 다르다 (`pre_id`·`post_id` 열이 행 단위로
    #: 일치함을 확인했다). 그래서 두 계열의 차는 **가중치 순열의 몫**이다.
    per_seed = [round(float(kk / gg), 4) if gg else None for kk, gg in zip(k, g)]
    out["separation_share"] = {
        "keepw_mean": round(float(k.mean()), 4), "global_mean": round(float(g.mean()), 4),
        "share_of_global": (round(share, 4) if share else None),
        "per_seed_share": per_seed,
        "note": "[확실] 같은 시드의 두 그래프는 위상이 같고 가중치 배치만 다르다. "
                "따라서 시드별 비는 같은 위상 위에서 잰 값이다. 다만 비의 분모가 "
                "작을 때 비가 크게 흔들리므로 계열 평균의 비를 함께 적는다 [추정]",
    }
    lines += ["", "## 좌우 분리의 몫 (계열 평균 기준)", "",
              f"- 전역 섞기 평균 {out['global']['mean']:+.4f}",
              f"- 가중치 보존(좌우 분리만 깸) 평균 {out['keepw']['mean']:+.4f}",
              f"- 비 = {out['separation_share']['share_of_global']} `[추정]`", ""]

    OUT_JSON.write_text(json.dumps(
        {"stage": "p0_family_stats", "registered": "P1-1 · P1-2", "date": "2026-11-16",
         "n_wiring_pairs_for_multiplicity": N_WIRING_PAIRS,
         "source": "reports/p0/paired_reanalysis.json", "families": out},
        ensure_ascii=False, indent=1), encoding="utf-8")
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"→ {OUT_MD}\n→ {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

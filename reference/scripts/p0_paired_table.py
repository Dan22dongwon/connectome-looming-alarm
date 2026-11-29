"""P0-3 표: **짝 재분석**과 논문에 실린 **독립 표본** 값을 나란히 놓는다.

새로 계산하는 것은 없다 `[확실]` - `reports/p0/paired_reanalysis.json`(짝)과
`results/f3_v2/*.json`(논문에 실린 값)을 읽어 표만 만든다. 기존 결과 파일은 고치지
않는다. 부호 규칙은 논문과 같다: 양수 = 원래 배선 ⑥이 더 많이 피한다.

    python scripts/p0_paired_table.py
"""

from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PAIRED = PROJECT_ROOT / "reports" / "p0" / "paired_reanalysis.json"
RESULTS = PROJECT_ROOT / "results" / "f3_v2"
OUT_JSON = PROJECT_ROOT / "reports" / "p0" / "paired_vs_independent.json"
OUT_MD = PROJECT_ROOT / "reports" / "p0" / "paired_vs_independent.md"

#: 팔 → (논문 값이 있는 파일, 그 안의 경로). D376 표가 반구 다섯을 모두 담는다.
PUBLISHED = {}
for _s in (1, 2, 3, 4, 5):
    PUBLISHED[f"circuit_shuffled_gf_s{_s}"] = ("f3_d327_tables_main.json",
                                               ("pairs", f"circuit_shuffled_gf_s{_s}"))
    PUBLISHED[f"circuit_hemi_gf_s{_s}"] = ("f3_d376_tables.json",
                                           ("pairs", f"circuit_hemi_gf_s{_s}"))
    PUBLISHED[f"circuit_keepw_gf_s{_s}"] = ("f3_d388_tables.json",
                                            ("pairs", f"circuit_keepw_gf_s{_s}"))
FAMILY = {"circuit_shuffled_gf": "전역 섞기 (좌우 분리 깸 + 가중치 순열)",
          "circuit_hemi_gf": "반구 보존 섞기 (좌우 분리 지킴)",
          "circuit_keepw_gf": "가중치 보존 전역 섞기 (좌우 분리만 깸)"}


def published_for(arm: str):
    if arm not in PUBLISHED:
        return None
    fname, path = PUBLISHED[arm]
    data = json.loads((RESULTS / fname).read_text(encoding="utf-8"))
    for key in path:
        data = data[key]
    return {"file": f"results/f3_v2/{fname}", "cell_mean": data["cell_mean"],
            "ci95": tuple(data["cell_mean_ci95"]), "n_a": data["n_a"], "n_b": data["n_b"]}


def main() -> int:
    paired = json.loads(PAIRED.read_text(encoding="utf-8"))["pairs"]
    rows = []
    for key, rec in paired.items():
        if rec.get("status"):
            rows.append({"key": key, "label": rec["label"], "status": rec["status"],
                         "gate": rec["gate"]})
            continue
        arm = rec["arm"]
        pub = published_for(arm)
        if arm == "engineered":
            d378 = json.loads((RESULTS / "f3_d378_tables.json").read_text(encoding="utf-8"))
            p = d378["pair_gf_minus_eng"]
            pub = {"file": "results/f3_v2/f3_d378_tables.json", "cell_mean": p["cell_mean"],
                   "ci95": tuple(p["cell_mean_ci95"]), "n_a": p["n_a"], "n_b": p["n_b"]}
        s = rec["stats"]
        excl_pair = not (s["cell_mean_ci95_pairboot"][0] <= 0 <= s["cell_mean_ci95_pairboot"][1])
        excl_env = not (s["cell_mean_ci95_envboot"][0] <= 0 <= s["cell_mean_ci95_envboot"][1])
        excl_pub = (None if pub is None
                    else not (pub["ci95"][0] <= 0 <= pub["ci95"][1]))
        rows.append({
            "key": key, "label": rec["label"], "arm": arm,
            "family": next((v for k, v in FAMILY.items() if arm.startswith(k)), "기타"),
            "paired": {"cell_mean": s["cell_mean"], "ci95": s["cell_mean_ci95_pairboot"],
                       "ci95_env_cluster": s["cell_mean_ci95_envboot"],
                       "n_pairs": s["n_pairs"],
                       "mcnemar_b": s["mcnemar_b_ref_only_dodge"],
                       "mcnemar_c": s["mcnemar_c_arm_only_dodge"],
                       "mcnemar_chi2_cc": s["mcnemar_chi2_cc"],
                       "excludes_zero": excl_pair, "excludes_zero_env": excl_env},
            "published_independent": pub,
            "published_excludes_zero": excl_pub,
            "verdict_changed": (None if excl_pub is None else bool(excl_pub != excl_pair)),
            "point_shift": (None if pub is None
                            else round(s["cell_mean"] - pub["cell_mean"], 4)),
            "plan_mismatch": rec["gate"]["plan_mismatch"],
        })
    payload = {"stage": "p0_paired_table", "registered": "P0-3", "date": "2026-11-16",
               "note": "[확실] 짝 값은 reports/p0/paired_reanalysis.json, 독립 표본 값은 "
                       "논문이 가리키는 results/f3_v2/*.json에서 그대로 읽었다. "
                       "새 측정·새 시뮬레이션 없음",
               "rows": rows}
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")

    lines = ["# P0-3 짝 재분석 대 논문의 독립 표본 값", "",
             "부호: 양수 = 원래 배선 ⑥이 더 많이 피한다. 판정 7칸(바닥 칸 제외) 칸 평균.",
             "짝 = 같은 `(env_id, episode_index)`에서 두 팔이 **같은 공**을 본 에피소드만.", "",
             "| 비교 | 계열 | 짝 공 | 계획 불일치 | 짝 칸평균 | 짝 95% | 환경 군집 95% |"
             " 논문(독립) 칸평균 | 논문 95% | 점추정 차 | 판정 바뀜 |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r.get("status"):
            lines.append(f"| {r['label']} | - | 0 | "
                         f"{r['gate']['plan_mismatch']} | 짝 불가 | - | - | - | - | - | - |")
            continue
        p, q = r["paired"], r["published_independent"]
        lines.append(
            f"| {r['label']} | {r['family']} | {p['n_pairs']} | {r['plan_mismatch']} | "
            f"{p['cell_mean']:+.4f} | [{p['ci95'][0]:+.4f}, {p['ci95'][1]:+.4f}] | "
            f"[{p['ci95_env_cluster'][0]:+.4f}, {p['ci95_env_cluster'][1]:+.4f}] | "
            f"{q['cell_mean']:+.4f} | [{q['ci95'][0]:+.4f}, {q['ci95'][1]:+.4f}] | "
            f"{r['point_shift']:+.4f} | {'예' if r['verdict_changed'] else '아니오'} |")
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n→ {OUT_MD}\n→ {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

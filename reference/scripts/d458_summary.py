"""D458: 재집계 요약 — C1 충분통계·gfio 연결·v1 대 v5 정지 (읽기만, 새 실행 없음).

[확실] 새 시뮬레이션·GPU 실행이 없다. 입력은 `data/derived/v0.3.0/*.parquet`,
`reports/d458/*.json`(D458 CPU 단위시험 산출), `results/f1/f1_settle_length_v{1,5}.json`,
`dist/d456_review_package/data_key/d45{0,2}_episodes.csv`뿐이다.
"""
from __future__ import annotations

import csv
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
D458 = ROOT / "reports" / "d458"

#: P0-4 짝 재분석의 실현별 칸 평균 차와 폐루프 방향 정확도
#: (출처: `reports/p0/realization_analysis.md` · `reports/p0/new_arms_table.md`).
GFIO_PAIR_DIFF = {1: +0.0813, 2: +0.0069, 3: +0.0064, 4: +0.0156, 5: +0.1029}
GFIO_DIR_ACC = {1: 0.59, 2: 0.7159, 3: 0.736, 4: 0.7177, 5: 0.5929}
GROUPS = ("LC4_left", "LC4_right", "LPLC2_left", "LPLC2_right")


def agg(stats: dict, gf: str) -> dict:
    """한 GF 세포의 입력 충분통계 요약 (합·제곱합·LC4 시냅스 몫)."""
    total = sum(stats[gf][k]["sum"] for k in GROUPS)
    sq = sum(stats[gf][k]["sumsq"] for k in GROUPS)
    lc4 = stats[gf]["LC4_left"]["sum"] + stats[gf]["LC4_right"]["sum"]
    ipsi_key = "left" if gf.endswith("left") else "right"
    ipsi = sum(stats[gf][k]["sum"] for k in GROUPS if k.endswith(ipsi_key))
    return {"sum": total, "sumsq": sq, "lc4_weight_share": round(lc4 / total, 6),
            "ipsi_sum": ipsi, "contra_sum": total - ipsi}


def pearson(xs, ys) -> float:
    mx, my = st.mean(xs), st.mean(ys)
    num = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    den = (sum((a - mx) ** 2 for a in xs) * sum((b - my) ** 2 for b in ys)) ** 0.5
    return num / den


def z_table(path: Path) -> dict:
    """등가성 시험 한 조건의 팔별 평균차와 z (무손상 대비)."""
    d = json.loads(path.read_text())
    out = {}
    for arm, rec in d.items():
        if arm == "intact":
            continue
        row = {}
        for sd in ("left", "right"):
            a, b = d["intact"][sd], rec[sd]
            se = (st.variance(a) / len(a) + st.variance(b) / len(b)) ** 0.5
            row[f"GF_{sd}"] = {"intact_mean": round(st.mean(a), 4),
                               "arm_mean": round(st.mean(b), 4),
                               "diff": round(st.mean(b) - st.mean(a), 4),
                               "z": round((st.mean(b) - st.mean(a)) / se, 2),
                               "n": len(a)}
        out[arm] = row
    return out


def side_env_overlap(path: Path) -> dict:
    """측(side)과 환경 번호가 겹치는지 — 원시 에피소드 표에서 직접 센다."""
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    envs = defaultdict(set)
    counts = defaultdict(int)
    for r in rows:
        envs[r.get("side", "")].add(int(r["env"]))
        counts[r.get("side", "")] += 1
    return {"n_rows": len(rows),
            "by_side": {(k or "(no ball)"): {"n": counts[k], "env_min": min(v),
                                             "env_max": max(v), "n_envs": len(v)}
                        for k, v in sorted(envs.items())}}


def standstill(label: str) -> dict:
    d = json.loads((ROOT / "results" / "f1" / f"f1_settle_length_{label}.json").read_text())
    w = d["window_quantities"]
    return {"thresholds": d["setup"]["thresholds"],
            "n_envs": d["first_standing_s"]["n_envs"],
            "n_reached": d["first_standing_s"]["n_reached"],
            "median_s": d["first_standing_s"]["median_s"],
            "share_all_four": d["share_all_four"],
            "share_per_condition": d["share_per_condition"],
            "foot_travel_max_m_median": w["foot_travel_max_m"]["median"],
            "base_speed_mean_m_s_median": w["base_speed_mean_m_s"]["median"],
            "head_rate_rms_median": w["head_rate_rms"]["median"],
            "feet_airborne_max_median": w["feet_airborne_max"]["median"],
            "airborne_bursts": d["airborne_bursts_ms"],
            "has_fall_field": "fall" in json.dumps(d)}


def main() -> int:
    gfs = json.loads((D458 / "gf_stats.json").read_text())
    out: dict = {"stage": "d458_summary",
                 "note": "[확실] 새 측정 없음 — 기존 표·원시 표의 재집계와 D458 CPU 단위시험의 요약"}
    out["c1_sufficient_statistics"] = {
        k: {"GF_left": agg(v, "GF_left"), "GF_right": agg(v, "GF_right"),
            "presyn_to_both_GF": v["presyn_to_both_GF"]}
        for k, v in gfs.items()}
    xs = [out["c1_sufficient_statistics"][f"gfio_s{s}"]["GF_left"]["lc4_weight_share"]
          for s in range(1, 6)]
    ys = [GFIO_PAIR_DIFF[s] for s in range(1, 6)]
    out["c1_gfio_link"] = {
        "note": "[추정] 실현 5개 · 자유도 3 — 탐색적이다. 해독기도 팔마다 재적합되어 공선성이 있다",
        "lc4_weight_share_GF_left": dict(zip(range(1, 6), xs)),
        "paired_cell_mean_diff": GFIO_PAIR_DIFF,
        "closed_loop_direction_accuracy": GFIO_DIR_ACC,
        "pearson_r_share_vs_paired_diff": round(pearson(xs, ys), 4),
        "pearson_r_share_vs_direction_accuracy": round(
            pearson(xs, [GFIO_DIR_ACC[s] for s in range(1, 6)]), 4)}
    out["c1_equivalence_tests"] = {
        "expansion1.5_speed0.5_n64": z_table(D458 / "equiv_test.json"),
        "expansion0.08_speed0.03_n128": z_table(D458 / "equiv_0.08.json"),
        "expansion0.25_speed0.08_n128": z_table(D458 / "equiv_0.25.json")}
    out["v1_vs_v5_standstill"] = {"v1": standstill("v1"), "v5": standstill("v5")}
    key = ROOT / "dist" / "d456_review_package" / "data_key"
    out["side_env_overlap"] = {}
    for name in ("d450_episodes.csv", "d452_episodes.csv"):
        path = key / name
        if path.is_file():
            out["side_env_overlap"][name] = side_env_overlap(path)
        else:
            out["side_env_overlap"][name] = "[모름] 표가 이 작업공간에 없다"
    dest = D458 / "d458_summary.json"
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {dest}")
    print("gfio r(LC4 share, paired diff) =", out["c1_gfio_link"]["pearson_r_share_vs_paired_diff"])
    print("v1 n_reached =", out["v1_vs_v5_standstill"]["v1"]["n_reached"],
          "/ v5 n_reached =", out["v1_vs_v5_standstill"]["v5"]["n_reached"])
    return 0


if __name__ == "__main__":
    sys.exit(main())

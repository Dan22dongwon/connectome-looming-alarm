"""D451 A - D450 결과의 독립 재집계: 분석 코드(d450_analysis)를 거치지 않고 원시 npz의 피격 배열(공 필터 접촉 누적)과
실행 기록의 has_ball만으로 (블록, 환경) 짝 2×2를 다시 세고, McNemar 정확 p · 효과크기 · 구간을 scipy로 따로 계산한다."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import beta, binomtest

ROOT = Path(__file__).resolve().parent.parent


def avoid_table():
    d = json.loads((ROOT / "reports/d450/confirm_main.json").read_text())
    out, disagree = {}, 0
    for b in d["blocks"]:
        if b.get("kind") != "gf":
            continue
        for r in b["episodes"]:
            z = np.load(ROOT / r["file"])
            hit_raw = z["hit"][-1] > 0.5
            for e, hb in enumerate(r["episode_records"]["has_ball"]):
                if hb:
                    disagree += int(bool(hit_raw[e]) != bool(r["episode_records"]["hit"][e]))
                    out.setdefault(b["angle"], {})[(b["block"], e)] = not bool(hit_raw[e])
    return out, disagree


def mcnemar(a, b):
    keys = sorted(set(a) & set(b))
    n11 = sum(a[k] and b[k] for k in keys); n10 = sum(a[k] and not b[k] for k in keys)
    n01 = sum(b[k] and not a[k] for k in keys); n00 = sum(not a[k] and not b[k] for k in keys)
    m = n10 + n01
    p = binomtest(n01, m, 0.5).pvalue if m else 1.0
    lo = beta.ppf(.025, n01, m - n01 + 1) if n01 else 0.0
    hi = beta.ppf(.975, n01 + 1, m - n01) if n01 < m else 1.0
    n = len(keys)
    return {"n": n, "both": n11, "only_first": n10, "only_second": n01, "neither": n00,
            "first_rate": (n11 + n10) / n, "second_rate": (n11 + n01) / n, "diff_second_minus_first": (n01 - n10) / n,
            "ci95_conditional_exact": [m / n * (2 * lo - 1), m / n * (2 * hi - 1)], "mcnemar_exact_p": float(p),
            "odds_ratio_discordant": n01 / n10 if n10 else None}


def main():
    A, dis = avoid_table()
    res = {"raw_vs_record_hit_disagreements": dis, "comparisons": {}}
    for f, s in (("G0", "TTC_d321"), ("G1sym", "TTC_d321"), ("G0", "G1sym")):
        res["comparisons"][f"{s}_vs_{f}"] = mcnemar(A[f], A[s])
    ana = json.loads((ROOT / "reports/d450/confirm_analysis.json").read_text())
    chk = {}
    for name, key in (("primary", "TTC_d321_vs_G0"), ("secondary", "TTC_d321_vs_G1sym"), ("exploratory", "G1sym_vs_G0")):
        a, r = ana[name], res["comparisons"][key]
        chk[name] = {"table_equal": (a["both"], a["only1"], a["only2"], a["neither"]) == (r["both"], r["only_first"], r["only_second"], r["neither"]),
                     "p_equal": abs(a["mcnemar_exact_p"] - r["mcnemar_exact_p"]) < 1e-9,
                     "ci_equal": max(abs(x - y) for x, y in zip(a["diff_ci95_conditional_exact"], r["ci95_conditional_exact"])) < 1e-9}
    res["check_vs_registered_analysis"] = chk
    (ROOT / "reports/d451/recount.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float))
    print(json.dumps(res, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()

"""D451 A - 블록 · 유형별 2×2와 두 추론 대상 구분.

(가) 사전 정의된 D450 분포 안: 짝 단위 정확 McNemar(등록 1차 · 보조 그대로 - 교체하지 않는다).
(나) 새 장면으로 일반화(유형을 더 넓은 모집단의 무작위 표본으로 볼 때): 유형 10개를 단위로 한 군집 수준 추론
     - 유형별 짝 차 d_t의 평균(동일 가중)과 t 구간(자유도 9) · 유형 단위 정확 부호 뒤집기(2^10) · 유형 재표집 붓스트랩.
     블록 8개를 단위로 한 같은 계산(시간 · 작업자 상태 의존 점검)도 낸다. 이 (나)는 민감도이며 판정이 아니다."""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
#: t 분포 0.975 분위수 (표준 표값, 자유도 1~30). scipy 없이도 같은 값을 낸다 - 시험이 공식 .venv에서 돈다(D452)
T975 = {1: 12.7062, 2: 4.3027, 3: 3.1824, 4: 2.7764, 5: 2.5706, 6: 2.4469, 7: 2.3646, 8: 2.3060, 9: 2.2622, 10: 2.2281,
        11: 2.2010, 12: 2.1788, 13: 2.1604, 14: 2.1448, 15: 2.1314, 16: 2.1199, 17: 2.1098, 18: 2.1009, 19: 2.0930, 20: 2.0860,
        21: 2.0796, 22: 2.0739, 23: 2.0687, 24: 2.0639, 25: 2.0595, 26: 2.0555, 27: 2.0518, 28: 2.0484, 29: 2.0452, 30: 2.0423}


def t975(df: int) -> float:
    if df in T975:
        return T975[df]
    from scipy.stats import t as tdist
    return float(tdist.ppf(0.975, df))

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))



def cluster_level(diffs, weights=None, seed=20261451):
    d = np.array(diffs, float)
    k = len(d)
    m, s = d.mean(), d.std(ddof=1)
    half = t975(k - 1) * s / np.sqrt(k)
    obs = abs(d.sum())
    flips = [abs(sum(sg * x for sg, x in zip(signs, d))) >= obs - 1e-12 for signs in itertools.product((1, -1), repeat=k)]
    rng = np.random.default_rng(seed)
    boot = [d[rng.integers(0, k, k)].mean() for _ in range(20000)]
    return {"k": k, "mean_of_cluster_diffs": float(m), "t_ci95": [float(m - half), float(m + half)],
            "sign_flip_exact_p": float(np.mean(flips)), "bootstrap_ci95": np.quantile(boot, [.025, .975]).tolist(),
            "cluster_diffs": d.round(4).tolist(), "sd": float(s)}


def main():
    from d451_recount import avoid_table, mcnemar
    A, _ = avoid_table()
    d = json.loads((ROOT / "reports/d450/confirm_main.json").read_text())
    ptype = {(int(k[5:]), x["env"]): x["type"] for k, pl in d["plans"].items() for x in pl}
    out = {}
    for f, s in (("G0", "TTC_d321"), ("G1sym", "TTC_d321"), ("G0", "G1sym")):
        name = f"{s}_vs_{f}"
        res = {"overall": mcnemar(A[f], A[s]), "by_block": {}, "by_type": {}}
        for group, keyfn in (("by_block", lambda k: k[0]), ("by_type", lambda k: ptype[k])):
            gs = sorted({keyfn(k) for k in A[f]})
            for g in gs:
                sub = [k for k in A[f] if keyfn(k) == g]
                res[group][str(g)] = mcnemar({k: A[f][k] for k in sub}, {k: A[s][k] for k in sub})
        res["generalisation_types_as_clusters"] = cluster_level([v["diff_second_minus_first"] for v in res["by_type"].values()])
        res["blocks_as_clusters"] = cluster_level([v["diff_second_minus_first"] for v in res["by_block"].values()])
        out[name] = res
        o = res["overall"]; g = res["generalisation_types_as_clusters"]; b = res["blocks_as_clusters"]
        print(f"\n== {name}: within-distribution diff {o['diff_second_minus_first']:+.3f} {np.round(o['ci95_conditional_exact'],3)} p {o['mcnemar_exact_p']:.2g}")
        print(f"   types-as-clusters mean {g['mean_of_cluster_diffs']:+.3f} t-CI {np.round(g['t_ci95'],3)} boot {np.round(g['bootstrap_ci95'],3)} signflip p {g['sign_flip_exact_p']:.3f}")
        print(f"   blocks-as-clusters mean {b['mean_of_cluster_diffs']:+.3f} t-CI {np.round(b['t_ci95'],3)} signflip p {b['sign_flip_exact_p']:.4f}")
        print("   block", {k: f"{v['first_rate']*32:.0f}/{v['second_rate']*32:.0f}" for k, v in res["by_block"].items()})
        print("   type ", {k: f"{v['both']},{v['only_first']},{v['only_second']},{v['neither']}" for k, v in res["by_type"].items()})
    (ROOT / "reports/d451/clusters.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()

"""D449 D - 256쌍 확인 실험 검정력 (정확 McNemar 양측 α 0.05, 정확 계산) · 불일치 비율 불확실성 · 설계 효과."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import beta, binom

ROOT = Path(__file__).resolve().parent.parent


def pairs(path, a="gf_G0_0.15", b="gf_TTC_d321_0.15"):
    d = json.loads((ROOT / path).read_text())
    blk = {x["name"]: x for x in d["blocks"]}
    def av(name):
        o = {}
        for r in blk[name]["episodes"]:
            for e, (hb, h) in enumerate(zip(r["episode_records"]["has_ball"], r["episode_records"]["hit"])):
                if hb:
                    o[e] = 0 if h else 1
        return o
    g, t = av(a), av(b)
    return [(g[e], t[e]) for e in sorted(g)]


def reject_table(D, alpha=0.05):
    """불일치 D개 중 한쪽이 k개일 때 정확 양측 이항 검정(p=0.5) 기각 여부."""
    k = np.arange(D + 1)
    cdf = binom.cdf(k, D, 0.5)
    sf = binom.sf(k - 1, D, 0.5)
    p = np.minimum(1.0, 2 * np.minimum(cdf, sf))
    return p <= alpha


def exact_power(n, pd, delta, alpha=0.05):
    """짝 n · 불일치 확률 pd · 차 delta = p10 − p01 → 정확 McNemar 검정력."""
    if delta >= pd:
        return None
    p10 = (pd + delta) / 2
    q = p10 / pd
    pw = 0.0
    for D in range(n + 1):
        wD = binom.pmf(D, n, pd)
        if wD < 1e-12:
            continue
        rej = reject_table(D, alpha)
        pw += wD * float((binom.pmf(np.arange(D + 1), D, q) * rej).sum())
    return pw


def main():
    pr = pairs("reports/d447/diag_main.json") + pairs("reports/d448/diag_main.json")
    n = len(pr)
    disc = sum(1 for g, t in pr if g != t)
    g_only = sum(1 for g, t in pr if g == 1 and t == 0)
    lo, hi = beta.ppf(.025, disc, n - disc + 1), beta.ppf(.975, disc + 1, n - disc)
    out = {"exploratory_pairs": {"n": n, "discordant": disc, "G0_only_avoid": g_only, "TTC_only_avoid": disc - g_only,
                                 "pd_hat": disc / n, "pd_cp95": [float(lo), float(hi)],
                                 "note": "[탐색] D447 + D448 (씨 둘). 검정력을 보장하는 근거로 쓰지 않고 범위로만 쓴다"},
           "grid": []}
    rs = json.loads((ROOT / "reports/d449/repeat_structure.json").read_text())["G0"]
    for pd in (0.30, 0.40, 0.50, 0.60, 0.70):
        for delta in (0.10, 0.15, 0.20):
            row = {"pd": pd, "delta": delta}
            for N in (128, 256, 384, 512):
                row[f"power_n{N}"] = exact_power(N, pd, delta)
            # 설계 효과 반영 (유효 표본 = 256 / DE)
            for de_key in ("design_effect_m2", "design_effect_m4", "design_effect_m8"):
                neff = int(256 / rs[de_key])
                row[f"power_256_{de_key}"] = exact_power(neff, pd, delta)
                row[f"neff_256_{de_key}"] = neff
            out["grid"].append(row)
    (ROOT / "reports/d449/power.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out["exploratory_pairs"], ensure_ascii=False))
    for r in out["grid"]:
        if r["delta"] == 0.15 or r["pd"] in (0.5, 0.6):
            print(r["pd"], r["delta"], {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k.startswith(("power", "neff"))})


if __name__ == "__main__":
    main()

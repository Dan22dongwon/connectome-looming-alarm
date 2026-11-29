"""D449 D - 반복 구조와 유효 표본 수: 같은 32환경 계획 틀(방위 8 × 4, 조준 부호, 발사 시각 흔들림만 씨마다 다름)에서
GF-G0 조준 0.15 블록 네 실행(D443 · D445 · D447 · D448, 씨 4개)의 환경별 회피 결과가 얼마나 장면에 묶이는지 본다.
같은 환경 번호 = 같은 방위 · 같은 조준 부호 · 같은 쪽. 환경 사이 상관(ICC, 이진 일원 분산분석)과 설계 효과."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RUNS = {"D443": "reports/d443/pilot_main.json", "D445": "reports/d445/pilot_main.json",
        "D447": "reports/d447/diag_main.json", "D448": "reports/d448/diag_main.json"}


def avoid_by_env(path, block):
    d = json.loads((ROOT / path).read_text())
    b = [x for x in d["blocks"] if x["name"] == block][0]
    out = {}
    for r in b["episodes"]:
        rec = r["episode_records"]
        for e, (hb, h) in enumerate(zip(rec["has_ball"], rec["hit"])):
            if hb:
                out[e] = 0 if h else 1
    plan = {e: p for r in b["episodes"] for e, p in enumerate(r["plan"]) if p}
    return out, plan


def icc_binary(mat):
    """일원 분산분석 ICC(1): 행 = 장면(환경), 열 = 반복."""
    k = mat.shape[1]
    grand = mat.mean()
    msb = k * ((mat.mean(1) - grand) ** 2).sum() / (mat.shape[0] - 1)
    msw = ((mat - mat.mean(1, keepdims=True)) ** 2).sum() / (mat.shape[0] * (k - 1))
    return (msb - msw) / (msb + (k - 1) * msw)


def main():
    res = {}
    for arm, block in (("G0", "gf_G0_0.15"),):
        cols, plans = [], []
        for run, path in RUNS.items():
            a, p = avoid_by_env(path, block)
            cols.append([a[e] for e in range(32)])
            plans.append(p)
        mat = np.array(cols, float).T                            # 32 × 4
        same = all(plans[0][e]["bearing_deg"] == p[e]["bearing_deg"] and plans[0][e]["aim_dy_m"] == p[e]["aim_dy_m"]
                   for p in plans for e in range(32))
        icc = icc_binary(mat)
        by_bearing = {}
        for e in range(32):
            key = f"{plans[0][e]['bearing_deg']:+g}° dy{plans[0][e]['aim_dy_m']:+.2f}"
            by_bearing.setdefault(key, []).extend(mat[e].tolist())
        rng = np.random.default_rng(20261401)
        boot = []
        for _ in range(4000):
            idx = rng.integers(0, 32, 32)
            boot.append(icc_binary(mat[idx]))
        res[arm] = {"runs": list(RUNS), "same_scenario_structure": same, "avoid_rate_per_run": mat.mean(0).tolist(),
                    "icc_env": float(icc), "icc_env_boot95": np.quantile(boot, [.025, .975]).tolist(),
                    "env_all_same_outcome": int(((mat.sum(1) == 0) | (mat.sum(1) == 4)).sum()),
                    "by_scenario_avoid": {k: float(np.mean(v)) for k, v in sorted(by_bearing.items())}}
        # 같은 씨 · 같은 계획을 m번 반복할 때 설계 효과 1 + (m − 1)·ICC
        for m in (2, 4, 8):
            res[arm][f"design_effect_m{m}"] = 1 + (m - 1) * icc
    (ROOT / "reports/d449/repeat_structure.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
